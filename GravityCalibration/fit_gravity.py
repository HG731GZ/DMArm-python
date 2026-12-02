"""从主端正反向启动力矩中点或历史匀速数据拟合等效质心，在新目录导出 URDF、MJCF 和误差对比。"""

import argparse
import csv
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import numpy as np
import pinocchio as pin
from scipy.optimize import minimize

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmarm import PROJECT_DIR
from GravityCalibration.history import fit_files
from GravityCalibration.poses import MEASURE_AXES
from GravityCalibration.sweep import Q_COLUMNS, SCAN_COLUMNS
from dmarm.control.Robot_UR import ArmModel, Robot_UR


MODEL_DIR = PROJECT_DIR / "ur_master_arm"
LINKS = tuple(f"DH{n}" for n in MEASURE_AXES)
BIN_RAD = np.deg2rad(0.75)  # 按被测轴实测角分箱，单位 rad
POSE_MATCH_RAD = np.deg2rad(0.4)  # 正反向六轴代表姿态允许的最大角差，单位 rad
SPEED_FRACTION = 0.25  # 匀速段实测速度和配对速度相对于目标速率的允许偏差
CRUISE_MARGIN_S = 0.12  # 匀速段两端各舍弃的过渡时间，单位 s
VELOCITY_WINDOW_S = 0.08  # 从角度增量核对实际匀速运动，中心左右各取的时长，单位 s
MIN_SAMPLES = 3  # 每一方向在同一角度箱至少需要的独立采样数
DEFAULT_MAX_CONDITION = 100.  # 拟合和离线选姿态共用的最大条件数
TRACKING_NM = (0., 0.35, 0.35, 0.12, 0.12, 0.12)  # 各轴指令与反馈中位偏差的绝对容许量，N·m


LEGACY_COLUMNS = ("can_cycle", "command_sequence", "elapsed_s", "axis", "role", "direction", "cruise",
                  "target_rad", "target_velocity_rad_s", "limited", *Q_COLUMNS,
                  "joint_velocity_rad_s", "command_motor_nm", "feedback_motor_nm")


@dataclass
class Pair:
    source: Path
    role: str
    axis: int
    q: tuple
    speeds: tuple
    torques: tuple

    @property
    def gravity(self):
        return (self.torques[0] + self.torques[1]) / 2


def read_onset(path):
    data = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8-sig", dtype=None))
    before_speed_flag = tuple(k for k in SCAN_COLUMNS if k not in ("overspeed_stop", "stop_velocity_rad_s"))
    previous_columns = tuple(k for k in before_speed_flag if k != "match_tolerance_rad")
    if data.dtype.names not in (previous_columns, before_speed_flag, SCAN_COLUMNS) or len(data) != 2 or tuple(data["direction"]) != (1, -1):
        raise ValueError(f"{path.name} 缺少完整的正反向启动记录")
    axis, role = int(data["axis"][0]), str(data["role"][0])
    if (axis not in MEASURE_AXES or role not in ("fit", "validation")
            or not np.all(data["axis"] == axis) or not np.all(data["role"] == role)):
        raise ValueError(f"{path.name} 两侧轴号或用途不匹配")
    numeric = np.column_stack([data[k] for k in data.dtype.names if k != "role"])
    q = np.column_stack([data[k] for k in Q_COLUMNS])
    torques = data["onset_joint_nm"]
    pair = Pair(path, role, axis, tuple(q), tuple(data["joint_velocity_rad_s"]), tuple(torques))
    tolerance = POSE_MATCH_RAD
    if "match_tolerance_rad" in data.dtype.names:
        tolerance = data["match_tolerance_rad"][0]
        if tolerance <= 0 or not np.all(data["match_tolerance_rad"] == tolerance):
            raise ValueError(f"{path.name} 两侧起点容差不一致或无效")
    if (not np.isfinite(numeric).all() or np.max(abs(q[0] - q[1])) > tolerance
            or not np.allclose(data["midpoint_joint_nm"], pair.gravity, rtol=0, atol=1e-9)
            or not np.allclose(torques, data["command_motor_nm"] * Robot_UR.ratio[axis - 1], rtol=0, atol=1e-9)
            or torques[0] < torques[1] or data["base_joint_nm"][0] != data["base_joint_nm"][1]):
        raise ValueError(f"{path.name} 起点、力矩或中点不一致")
    return pair


def read_pairs(path):
    data = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=",", encoding="utf-8-sig", dtype=None))
    if not len(data) or data.dtype.names != LEGACY_COLUMNS:
        raise ValueError(f"{path.name} 不是完整的重力采集文件")
    axis, role = int(data["axis"][0]), str(data["role"][0])
    if (axis not in MEASURE_AXES or role not in ("fit", "validation")
            or not np.all(data["axis"] == axis) or not np.all(data["role"] == role)
            or np.any(np.diff(data["can_cycle"]) <= 0)):
        raise ValueError(f"{path.name} 的被测轴、数据用途或轮号不一致")
    q = np.column_stack([data[col] for col in Q_COLUMNS])
    dq, ref = data["joint_velocity_rad_s"], data["target_velocity_rad_s"]
    torque = data["command_motor_nm"] * Robot_UR.ratio[axis - 1]
    discrepancy = data["feedback_motor_nm"] * Robot_UR.ratio[axis - 1] - torque
    t = data["elapsed_s"]
    if not np.isfinite(np.column_stack((q, dq, ref, torque, discrepancy, t))).all() or np.any(np.diff(t) <= 0):
        raise ValueError(f"{path.name} 的采样值无效或时间没有递增")
    left = np.maximum(0, np.searchsorted(t, t - VELOCITY_WINDOW_S, side="right") - 1)
    right = np.minimum(len(t) - 1, np.searchsorted(t, t + VELOCITY_WINDOW_S))
    travel = q[right, axis - 1] - q[left, axis - 1]
    dt = t[right] - t[left]
    position_speed = np.divide(travel, dt, out=np.zeros_like(travel), where=dt > 0)
    bins = np.rint(q[:, axis - 1] / BIN_RAD).astype(int)
    sides = []
    counts = {"文件": str(path), "用途": role, "采样拍": len(data)}
    for sign, label in ((1, "正向"), (-1, "反向")):
        cruise = (data["direction"] == sign) & (data["cruise"] == 1) & (sign * ref > 0)
        if cruise.any():
            cruise &= (t >= t[cruise].min() + CRUISE_MARGIN_S) & (t <= t[cruise].max() - CRUISE_MARGIN_S)
        good = (cruise & (data["limited"] == 0) & (abs(dq - ref) <= SPEED_FRACTION * abs(ref))
                & (abs(position_speed - ref) <= SPEED_FRACTION * abs(ref)))
        counts[label + "匀速中段拍"] = int(cruise.sum())
        counts[label + "限幅拍"] = int((cruise & (data["limited"] != 0)).sum())
        counts[label + "速度合格且未限幅拍"] = int(good.sum())
        side = {}
        for key in np.unique(bins[good]):
            use = good & (bins == key)
            if use.sum() < MIN_SAMPLES:
                continue
            cmd = np.median(torque[use])
            if abs(np.median(discrepancy[use])) > TRACKING_NM[axis - 1] + 0.1 * abs(cmd):
                continue
            side[key] = np.median(q[use], axis=0), np.median(dq[use]), cmd, np.median(abs(ref[use]))
        sides.append(side)
        counts[label + "可用角度箱"] = len(side)
    pairs = []
    for key in sorted(sides[0].keys() & sides[1].keys()):
        qa, va, ta, speed = sides[0][key]
        qb, vb, tb, _ = sides[1][key]
        if np.max(abs(qa - qb)) <= POSE_MATCH_RAD and abs(va + vb) <= SPEED_FRACTION * speed:
            pairs.append(Pair(path, role, axis, (qa, qb), (va, vb), (ta, tb)))
    counts["配对角度箱"] = len(pairs)
    return pairs, counts


def com_regressor_columns(model):
    """取被测连杆局部 x、y 一阶矩的回归列和质量，DH6 固定使用 CAD 惯性参数。"""
    joint_ids = [model.getJointId(f"joint{n}") for n in MEASURE_AXES]
    columns = [10 * (j - 1) + k for j in joint_ids for k in (1, 2)]
    masses = np.repeat([model.inertias[j].mass for j in joint_ids], 2)
    return columns, masses


def equations(arm, pairs):
    """返回关节侧 CAD 重力和相对于被测连杆局部质心 x、y（m）的线性系数。"""
    model = arm.model
    data = model.createData()
    zero = np.zeros(model.nv)
    columns, masses = com_regressor_columns(model)
    design = np.zeros((len(pairs), len(columns)))
    cad = np.zeros(len(pairs))
    for i, pair in enumerate(pairs):
        j = pair.axis - 1
        for angles in pair.q:
            config = arm.configuration(angles)
            cad[i] += 0.5 * pin.computeGeneralizedGravity(model, data, config)[j]
            y = pin.computeJointTorqueRegressor(model, data, config, zero, zero)
            design[i] += 0.5 * y[j, columns] * masses
    return design, cad


def estimate(design, residual, pairs, max_shift, max_condition):
    """每个完整往返等权，在可辨识子空间内限制每个连杆的平面质心位移。"""
    train = np.array([p.role == "fit" for p in pairs])
    if not train.any():
        raise ValueError("没有可拟合的正反向角度对，请查看各文件的配对统计")
    counts = Counter(p.source for p in pairs if p.role == "fit")
    weights = np.array([1 / np.sqrt(counts[p.source]) for p in pairs if p.role == "fit"])
    a = design[train] * weights[:, None]
    b = residual[train] * weights
    _, singular, vt = np.linalg.svd(a, full_matrices=False)
    keep = singular > singular[0] / max_condition
    basis = vt[keep].T
    if not basis.shape[1]:
        raise ValueError("采集姿态没有可辨识的重力参数方向")
    # 用最大位移作单位，优化变量只沿保留方向变化，未观测方向取 CAD 值。
    x = (a @ basis) * max_shift
    z = np.linalg.lstsq(x, b, rcond=None)[0]

    def remaining(z):
        return 1 - np.sum((basis @ z).reshape(-1, 2) ** 2, axis=1)

    if np.min(remaining(z)) < 0:
        axes = basis.reshape(len(LINKS), 2, -1)
        result = minimize(
            lambda v: 0.5 * np.sum((x @ v - b) ** 2), np.zeros(basis.shape[1]),
            jac=lambda v: x.T @ (x @ v - b), method="SLSQP",
            constraints=[{"type": "ineq", "fun": remaining,
                          "jac": lambda v: -2 * np.einsum("ij,ijk->ik", (basis @ v).reshape(-1, 2), axes)}],
            options={"ftol": 1e-11, "maxiter": 300},
        )
        if not result.success:
            raise ValueError(f"带质心位移约束的拟合未收敛：{result.message}")
        z = result.x
    return (basis @ z).reshape(-1, 2) * max_shift, singular, basis.shape[1]


def export_models(directory, shifts):
    """两个模型共用同一组六个连杆坐标系及网格目录，仅写入拟合的质心分量。"""
    urdf = ET.parse(MODEL_DIR / "ur_master_arm.urdf")
    mjcf = ET.parse(MODEL_DIR / "ur_master_arm.xml")
    changes = {}
    for name, shift in zip(LINKS, shifts):
        origin = urdf.find(f"link[@name='{name}']/inertial/origin")
        body = mjcf.find(f".//body[@name='{name}']/inertial")
        before = np.array(origin.attrib["xyz"].split(), dtype=float)
        if not np.allclose(before, np.array(body.attrib["pos"].split(), dtype=float), atol=1e-10, rtol=0):
            raise ValueError(f"原始 URDF 与 MJCF 的 {name} 质心不一致")
        after = before.copy()
        after[:2] += shift
        xyz = " ".join(f"{value:.15g}" for value in after)
        origin.set("xyz", xyz)
        body.set("pos", xyz)
        changes[name] = {"原质心_m": before.tolist(), "新质心_m": after.tolist(), "平面修正_mm": (shift * 1000).tolist()}
    for tree, filename in ((urdf, "ur_master_arm_calibrated.urdf"), (mjcf, "ur_master_arm_calibrated.xml")):
        tree.write(directory / filename, encoding="utf-8", xml_declaration=True)
    shutil.copytree(MODEL_DIR / "meshes", directory / "meshes")
    return changes


def verify_export(directory, pairs, prediction):
    """重载两份模型，核对在全部实测配对姿态下的无倍率重力矩。"""
    models = (ArmModel.from_urdf(directory / "ur_master_arm_calibrated.urdf"),
              ArmModel(pin.buildModelFromMJCF(str(directory / "ur_master_arm_calibrated.xml"))))
    differences = []
    for arm in models:
        data = arm.model.createData()
        values = [np.mean([arm.motor_gravity(q, data)[p.axis - 1] * Robot_UR.ratio[p.axis - 1] for q in p.q])
                  for p in pairs]
        differences.append(float(np.max(abs(np.array(values) - prediction))))
    if max(differences) > 1e-7:
        raise ValueError(f"导出重载后的重力矩与拟合结果不一致，最大偏差 {max(differences):g} N·m")
    return differences


def write_comparison(directory, pairs, cad, corrected, measured):
    with (directory / "pairs.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "role", "axis", *Q_COLUMNS, "dq_forward", "dq_reverse", "tau_forward_nm",
                         "tau_reverse_nm", "friction_half_difference_nm", "measured_g_nm", "cad_g_nm", "fitted_g_nm"))
        for i, pair in enumerate(pairs):
            positive, negative = pair.torques
            writer.writerow((str(pair.source), pair.role, pair.axis, *np.mean(pair.q, axis=0), *pair.speeds,
                             positive, negative, (positive - negative) / 2, measured[i], cad[i], corrected[i]))
    metrics = {}
    for role, label in (("fit", "拟合"), ("validation", "留出验证")):
        metrics[label] = {}
        for axis in sorted({p.axis for p in pairs if p.role == role}):
            use = np.array([p.role == role and p.axis == axis for p in pairs])
            before, after = (float(np.sqrt(np.mean((v[use] - measured[use]) ** 2))) for v in (cad, corrected))
            metrics[label][f"J{axis}"] = {"配对数": int(use.sum()), "CAD_RMS_Nm": before, "修正_RMS_Nm": after}
            print(f"{label} J{axis}　{use.sum()} 对　RMS {before:.4f} → {after:.4f} N·m")
    return metrics


def fit(directories, output, max_shift_mm, max_condition):
    if not (np.isfinite(max_shift_mm) and max_shift_mm > 0 and np.isfinite(max_condition) and max_condition > 1):
        raise ValueError("最大质心位移须为正数，最大条件数须大于 1")
    paths = sorted({p.resolve() for directory in directories for p in fit_files(directory)})
    if not paths:
        raise ValueError("所选目录缺少完整姿态记录或历史采集 CSV")
    if output.exists():
        raise ValueError(f"输出目录已经存在，请指定新目录：{output}")
    pairs, coverage = [], []
    methods = {p.name.split("_", 1)[0] for p in paths}
    if len(methods) > 1:
        raise ValueError("启动中点与历史匀速样本须分别拟合")
    for path in paths:
        if path.name.startswith("onset_"):
            pair = read_onset(path)
            pairs.append(pair)
            coverage.append({"文件": str(path), "用途": pair.role, "启动力矩_Nm": list(pair.torques),
                             "启动中点_Nm": pair.gravity})
            print(f"{path.name}　正向 {pair.torques[0]:+.3f}　反向 {pair.torques[1]:+.3f}　中点 {pair.gravity:+.3f} N·m")
            continue
        samples, counts = read_pairs(path)
        pairs.extend(samples)
        coverage.append(counts)
        print(f"{path.name}　正/反向可用箱 {counts['正向可用角度箱']}/{counts['反向可用角度箱']}　配对 {len(samples)}")
    if not pairs:
        raise ValueError("没有匹配的匀速样本。请核对实测速率、六轴姿态、限幅及力矩跟踪")
    arm = ArmModel.from_urdf(MODEL_DIR / "ur_master_arm.urdf")
    design, cad = equations(arm, pairs)
    measured = np.array([p.gravity for p in pairs])
    shifts, singular, rank = estimate(design, measured - cad, pairs, max_shift_mm / 1000, max_condition)
    corrected = cad + design @ shifts.ravel()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        # 先完整生成并校验，再一次发布整个目录，失败不会混入旧结果。
        stage = Path(temp) / "models"
        stage.mkdir()
        changes = export_models(stage, shifts)
        differences = verify_export(stage, pairs, corrected)
        print(f"可辨识方向 {rank}/{design.shape[1]}　各连杆最大允许位移 {max_shift_mm:g} mm")
        if rank < design.shape[1]:
            print("本次仅修正已观测到的参数组合。可改变肘部伸展程度和腕部朝向后补采。")
        for name, shift in zip(LINKS, shifts * 1000):
            suffix = "（达到位移约束）" if np.linalg.norm(shift) >= 0.999 * max_shift_mm else ""
            print(f"{name}　Δx {shift[0]:+.2f} mm　Δy {shift[1]:+.2f} mm{suffix}")
        metrics = write_comparison(stage, pairs, cad, corrected, measured)
        if not metrics["留出验证"]:
            print("本批没有可用的留出验证姿态。")
        report = {"可辨识方向数": rank, "候选方向数": design.shape[1], "最大条件数": max_condition,
                  "采集轴": MEASURE_AXES, "固定使用CAD的末端连杆": "DH6",
                  "奇异值": singular.tolist(), "最大平面位移_mm": max_shift_mm,
                  "基准URDF": str(MODEL_DIR / "ur_master_arm.urdf"), "质心": changes,
                  "关节侧无倍率误差": metrics, "采样": coverage, "URDF和MJCF重载最大偏差_Nm": differences}
        (stage / "fit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(output)
    print(f"模型及对比结果　{output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path, help="一个或多个重力标定会话目录")
    parser.add_argument("--output", type=Path, help="新建的结果目录，默认在首个会话目录内按时间命名")
    parser.add_argument("--max-shift-mm", type=float, default=20., help="各连杆平面质心修正上限，默认 20 mm")
    parser.add_argument("--max-condition", type=float, default=DEFAULT_MAX_CONDITION,
                        help="保留奇异值方向的最大条件数，默认 100")
    args = parser.parse_args()
    output = args.output or args.directories[0] / datetime.now().strftime("fit_%Y%m%d_%H%M%S_%f")
    try:
        fit(args.directories, output.resolve(), args.max_shift_mm, args.max_condition)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"拟合未完成：{error}\n")


if __name__ == "__main__":
    main()
