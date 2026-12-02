"""用主端碰撞网格和重力回归矩阵生成标定中心，复核后写入姿态文件。"""

from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import coal
import numpy as np
import pinocchio as pin

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmarm.control.Robot_UR import ASSEMBLY_DH_RAD, ArmModel
from GravityCalibration.fit_gravity import DEFAULT_MAX_CONDITION, MODEL_DIR, com_regressor_columns
from GravityCalibration.poses import CalibrationPose, DEFAULT_POSE_FILE, MEASURE_AXES


FIT_COUNT, VALIDATION_COUNT = 6, 2  # 不同中心的数量
HALF_SPAN_DEG = 6  # 额外复核默认往返的两端，单位 °
# J1 绕铅垂轴，固定在主端预设角。J2～J6 在下列 DH 角范围内以 5° 为格点选中心。
J1_DEG = -90
LOW_DEG = np.array((-90, -140, -135, 25, -80))
HIGH_DEG = np.array((15, -50, 10, 135, 80))
ADJACENT, NONADJACENT, MOUNTING_PLANE, JOINT_MATE = range(4)
MIN_GAPS_M = np.array((0.0002, 0.005, 0.010))  # 相邻非配合件、非相邻连杆、活动件至安装面的间隙，单位 m
MATE_TOLERANCE_M = 1e-6  # 装配配合件对比 CAD 零位嵌入深度的数值容差，单位 m

# 每个关节随动侧的轴或支架与上一级的两个配合件在 CAD 装配位贴合或嵌套。
# 这些配合单独对照装配位的有符号间距，其余相邻零件要求正间隙。
JOINT_MATES = {
    1: ("shoulder_shaft", ("base_bracket", "dm4340_housing")),
    2: ("output_shaft", ("shoulder_bracket", "dm4340_housing")),
    3: ("output_shaft", ("elbow_bracket", "dm4340_housing")),
    4: ("wrist_b_bracket", ("wrist_a_bracket", "dm4310_housing")),
    5: ("wrist_b_bracket", ("wrist_b_bracket", "dm4310_housing")),
    6: ("tool_coupler", ("wrist_b_bracket", "dm4310_housing")),
}


class PoseGeometry:
    def __init__(self, arm, geometry):
        self.arm, self.geometry = arm, geometry
        self.data = arm.model.createData()
        parts = [Path(o.meshPath).stem.removesuffix("_hull") for o in geometry.geometryObjects]
        for obj in geometry.geometryObjects:
            mesh = obj.geometry
            mesh.buildConvexRepresentation(True)
            obj.geometry = mesh.convex
        floor = geometry.addGeometryObject(pin.GeometryObject(
            "mounting_plane", 0, pin.SE3.Identity(), coal.Halfspace(0., 0., 1., 0.)))
        objects = geometry.geometryObjects
        groups = []
        link_order = sorted(range(floor), key=lambda i: objects[i].parentJoint)
        for i, j in combinations((*link_order, floor), 2):
            parent, child = objects[i].parentJoint, objects[j].parentJoint
            if parent == child:
                continue
            if j == floor:
                group = MOUNTING_PLANE
            elif arm.model.parents[child] == parent:
                rotating, seats = JOINT_MATES[child]
                group = JOINT_MATE if parts[j] == rotating and parts[i] in seats else ADJACENT
            else:
                group = NONADJACENT
            geometry.addCollisionPair(pin.CollisionPair(i, j))
            groups.append(group)
        self.geom_data = geometry.createData()
        self.groups = np.array(groups)
        self.required = self.distances(np.rad2deg(ASSEMBLY_DH_RAD))
        self.required[self.groups == JOINT_MATE] -= MATE_TOLERANCE_M
        for group, gap in enumerate(MIN_GAPS_M):
            self.required[self.groups == group] = gap

    def distances(self, dh_deg):
        q = self.arm.configuration(np.deg2rad(dh_deg))
        pin.computeDistances(self.arm.model, self.data, self.geometry, self.geom_data, q)
        return np.array([r.min_distance for r in self.geom_data.distanceResults])

    def clear(self, dh_deg):
        return np.all(self.distances(dh_deg) >= self.required)


def static_poses(center):
    """逐个给出中心及被测轴的正负端点，均为独立的静态配置。"""
    yield center
    for axis in MEASURE_AXES:
        for offset in (-HALF_SPAN_DEG, HALF_SPAN_DEG):
            endpoint = center.copy()
            endpoint[axis - 1] += offset
            yield endpoint


def select_centers(arm, geometry):
    rng = np.random.default_rng(4310)
    grid = rng.integers(LOW_DEG // 5, HIGH_DEG // 5 + 1, size=(160, 5)) * 5
    candidates = [np.r_[J1_DEG, angles] for angles in np.unique(grid, axis=0)]
    centers = np.array([q for q in candidates if all(geometry.clear(p) for p in static_poses(q))])
    if len(centers) < FIT_COUNT + VALIDATION_COUNT:
        raise ValueError("满足静态间隙的候选中心不足")

    data, zero = arm.model.createData(), np.zeros(arm.model.nv)
    columns, masses = com_regressor_columns(arm.model)
    blocks = []
    for center in centers:
        q = arm.configuration(np.deg2rad(center))
        regressor = pin.computeJointTorqueRegressor(arm.model, data, q, zero, zero)
        blocks.append(regressor[np.ix_(np.array(MEASURE_AXES) - 1, columns)] * masses)
    # 用被测轴的重力方程选取质心分量条件数最小的一组。
    draws = np.array([rng.choice(len(centers), FIT_COUNT, replace=False) for _ in range(512)])
    designs = np.array(blocks)[draws].reshape(len(draws), FIT_COUNT * len(MEASURE_AXES), len(columns))
    singular = np.linalg.svd(designs, compute_uv=False)
    best = np.argmax(singular[:, -1] / singular[:, 0])
    if singular[best, -1] <= singular[best, 0] / DEFAULT_MAX_CONDITION:
        raise ValueError("拟合中心不足以按当前拟合阈值区分全部质心分量")
    chosen = draws[best].tolist()
    # 在 J2～J6 的归一化姿态角域中，依次留出距已选中心最远的姿态。
    scaled = centers[:, 1:] / (HIGH_DEG - LOW_DEG)
    for _ in range(VALIDATION_COUNT):
        distances = np.linalg.norm(scaled[:, None, :] - scaled[chosen], axis=2)
        chosen.append(int(np.argmax(distances.min(axis=1))))
    return centers[chosen], singular[best]


def main():
    urdf = str(MODEL_DIR / "ur_master_arm.urdf")
    arm = ArmModel.from_urdf(urdf)
    collision = pin.GeometryType.COLLISION
    urdf_geometry = PoseGeometry(arm, pin.buildGeomFromUrdf(arm.model, urdf, collision, package_dirs=[str(MODEL_DIR)]))
    centers, singular = select_centers(arm, urdf_geometry)

    mjcf = str(MODEL_DIR / "ur_master_arm.xml")
    mj_arm = ArmModel(pin.buildModelFromMJCF(mjcf))
    mj_geometry = PoseGeometry(mj_arm, pin.buildGeomFromMJCF(mj_arm.model, mjcf, collision))
    for name, geometry in (("URDF", urdf_geometry), ("MJCF", mj_geometry)):
        closest = np.min([geometry.distances(p) for center in centers for p in static_poses(center)], axis=0)
        if not np.all(closest >= geometry.required):
            raise ValueError(f"{name} 中心或往返端点未通过零件间隙及关节装配配合检查")
        gaps_mm = 1000 * np.array([closest[geometry.groups == k].min() for k in range(len(MIN_GAPS_M))])
        print(f"{name} 最小间隙（相邻非配合件、非相邻连杆、安装面） mm：{gaps_mm.round(3)}")
    poses = [CalibrationPose("fit" if i < FIT_COUNT else "validation", tuple(map(int, q)))
             for i, q in enumerate(centers)]
    rows = [json.dumps(asdict(p)) for p in poses]
    with TemporaryDirectory(dir=DEFAULT_POSE_FILE.parent) as directory:
        output = Path(directory) / DEFAULT_POSE_FILE.name
        output.write_text("[\n  " + ",\n  ".join(rows) + "\n]\n", encoding="utf-8")
        output.replace(DEFAULT_POSE_FILE)
    print(f"{FIT_COUNT} 个拟合中心，{VALIDATION_COUNT} 个留出中心。"
          f"拟合中心秩 {len(singular)}，条件数 {singular[0] / singular[-1]:.2f}。\n{DEFAULT_POSE_FILE}")


if __name__ == "__main__":
    main()
