"""把已有遥操作日志按顺序送入项目控制器，生成上线算法的离线预览。"""

from collections import deque
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main as settings
from dmarm.canfd.CanWorker import ForceMode
from dmarm.canfd.DMMotor import Feedback
from dmarm.control.ArmController import ArmController
from dmarm.control.FreeSpacePredictor import PredictionConfig
from dmarm.control.Robot_UR import ArmModel, Robot_UR
from dmarm.teleop.TeleopLog import CSV_COLUMNS, SLAVE_JOINT_FIELDS, TIMING_COLUMNS, TeleopSample
from dmarm.teleop.UdpClass import MasterCommand, SlaveFrame
from dmarm.teleop.UdpProtocol import FeedbackTiming, master_payload


def read_motor_feedback(row, name):
    prefix = f"master_{name}_motor_"

    def recorded_int(field):
        # 旧采集文件可能缺原始码和板卡时刻，预览输出保留这些字段的空值。
        value = row.get(prefix + field)
        return None if value in (None, "NULL") else int(value)

    return Feedback(
        float(row[prefix + "position_rad"]), float(row[prefix + "velocity_rad_s"]),
        float(row[prefix + "torque_nm"]), 0, 0, int(row[prefix + "status"]),
        recorded_int("position_code"), recorded_int("velocity_code"), recorded_int("torque_code"),
        float(row.get(prefix + "position_velocity_rad_s", "nan")),
        float(row.get(prefix + "position_velocity_weight", 0)),
        recorded_int("rx_timestamp_us"), float(row.get(prefix + "vmax_rad_s", "nan")),
    )


def main():
    prediction = PredictionConfig.load()
    parser = argparse.ArgumentParser(description="按当前控制参数离线预览已有轨迹；不连接 CAN 或 UDP。")
    parser.add_argument("source", type=Path, help="输入遥操作日志")
    parser.add_argument("--output", type=Path, required=True, help="预览输出目录")
    parser.add_argument("--prediction", action="store_true", help="在离线预览中启用预测位置补偿")
    parser.add_argument("--weight", type=float, nargs=6, default=prediction.position_weight,
                        help="J1～J6 的预测位置补偿权重，默认读取自由空间预测配置")
    args = parser.parse_args()
    with args.source.open(encoding="utf-8-sig", newline="") as source:
        numeric = [i for i, name in enumerate(next(csv.reader(source))) if name not in TIMING_COLUMNS]
    raw = np.genfromtxt(args.source, delimiter=",", names=True, encoding="utf-8-sig", usecols=numeric,
                        missing_values="NULL", filling_values=np.nan)
    p = prediction.model_parameters()
    arm_model = ArmModel.from_urdf(settings.ARM_MODEL_URDF)
    ctl = ArmController(settings.UR_HOME_RAD, settings.GRAVITY_GAIN, settings.GRAVITY_AXES,
                        arm_model=arm_model, gravity_data=arm_model.model.createData(),
                        force_stiffness=settings.FORCE_FEEDBACK_STIFFNESS_NM_PER_RAD,
                        force_damping=settings.FORCE_FEEDBACK_DAMPING_NM_S_PER_RAD,
                        force_velocity_filter_s=settings.FORCE_FEEDBACK_VELOCITY_FILTER_S,
                        force_limit=settings.FORCE_FEEDBACK_LIMIT_NM,
                        replay_deadband=settings.TORQUE_REPLAY_DEADBAND_NM, replay_gain=settings.TORQUE_REPLAY_GAIN,
                        replay_release_gain=settings.HYBRID_RELEASE_GAIN,
                        feedback_energy_capacity=settings.FEEDBACK_ENERGY_CAPACITY_J,
                        force_prediction_enabled=args.prediction, force_prediction_weight=args.weight,
                        free_space_parameters=p)
    t = raw["elapsed_s"]
    groups = {}
    for side, fields in (("master", ("q_rad", "dq_rad_s")),
                         ("slave", (field for _, field in SLAVE_JOINT_FIELDS))):
        for field in fields:
            groups[side + "_" + field] = np.column_stack([raw[f"{side}_j{i}_{field}"] for i in range(1, 7)])
    history = deque()
    retention = settings.UDP_TIMEOUT_S + max(p.delay) + 2 * p.step_s
    frame = None
    previous_key = None
    torque = np.zeros((len(t), 6))
    original = np.zeros_like(torque)
    elapsed = []
    ready_rows = 0
    evaluated = np.zeros(len(t), dtype=bool)
    args.output.mkdir(parents=True, exist_ok=True)
    with args.source.open(encoding="utf-8-sig", newline="") as source, (
        args.output / "live_model_preview.csv"
    ).open("w", encoding="utf-8-sig", newline="") as output:
        # 从原始十进制文本读取会话等整数字段，保留 uint64 的全部有效位。
        source_rows = csv.DictReader(source)
        writer = csv.writer(output)
        writer.writerow(CSV_COLUMNS)
        for k, now in enumerate(t):
            src = next(source_rows)
            master_q = groups["master_q_rad"][k]
            master_dq = groups["master_dq_rad_s"][k]
            history.append(MasterCommand(float(now), tuple(master_q)))
            while len(history) > 1 and history[1].sent_at < now - retention:
                history.popleft()
            wall = raw["slave_received_unix_s"][k]
            frame_key = (src["slave_session"], src["fb_seq"])
            if src["fb_seq"] == "NULL":
                frame = previous_key = None
            elif frame_key != previous_key:
                timing = FeedbackTiming(*(int(src[name]) for name in FeedbackTiming._fields))
                received = float(now - (raw["time_unix_s"][k] - wall))
                frame = SlaveFrame(
                    reference_source=int(src["slave_reference_source"]), teleop_state=int(src["slave_teleop_state"]),
                    **{attr: tuple(groups["slave_" + field][k]) for attr, field in SLAVE_JOINT_FIELDS},
                    grip=tuple(raw[f"slave_gripper_{field}"][k] for field in ("open", "current_raw", "position_raw")),
                    received=received, wall_time=float(wall), generation=int(src["slave_generation"]),
                    timing=timing, t4_us=int(src["t4_us"]))
                previous_key = frame_key
            feedback = tuple(read_motor_feedback(src, f"j{i}") for i in range(1, 7))
            begin = perf_counter()
            has_motion = frame is not None and frame.has_motion
            if has_motion:
                ctl.update_velocity_error(feedback, frame.dq, float(now), settings.FORCE_FEEDBACK_MAX_AGE_S)
            else:
                ctl.reset_velocity_filter()
            if has_motion and args.prediction and frame.received >= history[0].sent_at:
                ctl.update_prediction(feedback, frame, tuple(history), float(now), settings.FORCE_FEEDBACK_MAX_AGE_S)
                ready_rows += 1
            if has_motion and (not args.prediction or ctl.prediction_observation is not None):
                torque[k] = ctl.impedance_torque(feedback, frame.q) * Robot_UR.ratio
                error = Robot_UR.wrap(np.asarray(frame.q) - Robot_UR.motor2dh([fb.position for fb in feedback]))
                original[k] = np.clip(ctl.force_stiffness * error + ctl.local_damping_torque,
                                      -ctl.force_limit, ctl.force_limit)
                evaluated[k] = True
            elapsed.append(perf_counter() - begin)
            grip = None if src["master_gripper_motor_status"] == "NULL" else read_motor_feedback(src, "gripper")
            # 候选力矩写入真实日志序列化入口；开关状态及 MIT 指令列保留原日志，不代表预览力矩已实际输出。
            force_mode = ForceMode.IMPEDANCE if src["master_force_feedback_on"] == "1" else None
            if src.get("master_torque_replay_on") == "1":
                force_mode = ForceMode.REPLAY
            state = SimpleNamespace(opened=True, streaming=True, faulted=False, hybrid=None, energy=None,
                feedback_at=float(now - raw["master_feedback_max_age_ms"][k] / 1000),
                cycles=int(raw["master_can_cycle"][k]), force_mode=force_mode,
                motors=tuple(("MIT", fb) for fb in (*feedback, grip)),
                commands=tuple(raw[f"master_j{i}_mit_command_nm"][k] for i in range(1, 7)),
                filtered_velocity_error=ctl.filtered_velocity_error,
                local_damping_torque=ctl.local_damping_torque,
                force_prediction_enabled=args.prediction, force_prediction_weight=tuple(ctl.force_prediction_weight),
                prediction=ctl.prediction_observation)
            payload = master_payload(master_q, master_dq, float(raw["master_udp_grip_1"][k]))
            sample = TeleopSample(float(now), float(raw["time_unix_s"][k]), state, payload, frame)
            writer.writerow(sample.csv_row(0.))
    dt = np.r_[np.diff(t), 0.] * evaluated
    duration = sum(dt)

    def rms(values):
        return np.sqrt(np.sum(values ** 2 * dt[:, None], axis=0) / duration)

    work = np.sum(np.maximum(0, -torque * groups["master_dq_rad_s"]) * dt[:, None], axis=0)
    original_rms, output_rms = rms(original), rms(torque)
    result = dict(说明="按固定的历史轨迹预览当前控制器与日志序列化；未打开 CAN 或 UDP，不模拟人机闭环。",
                  source=str(args.source), prediction_enabled=args.prediction, prediction_weight=args.weight,
                  stiffness_nm_per_rad=ctl.force_stiffness.tolist(), damping_nm_s_per_rad=ctl.force_damping.tolist(),
                  feedback_limit_nm=ctl.force_limit.tolist(),
                  row_count=len(t), ready_rows=ready_rows, csv_columns=len(CSV_COLUMNS),
                  original_rms_nm=original_rms.tolist(), output_rms_nm=output_rms.tolist(),
                  rms_reduction_percent=[float(100 * (1 - out / base)) if base > 0 else None
                                         for base, out in zip(original_rms, output_rms)],
                  net_feedback_work_j=np.sum(torque * groups["master_dq_rad_s"] * dt[:, None], axis=0).tolist(),
                  resisting_work_j=work.tolist(), total_resisting_work_j=float(sum(work)),
                  computation_ms=np.quantile(np.array(elapsed) * 1000, [.5, .99, 1]).tolist(),
                  slowest_at_elapsed_s=float(t[np.argmax(elapsed)]))
    (args.output / "live_model_preview.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
