"""按遥操作节拍采样，在后台将自动或手动记录的主从数据分次写入 CSV。"""

import csv
from datetime import datetime
from itertools import chain
from queue import SimpleQueue
from threading import Thread
from time import perf_counter, time
from typing import NamedTuple

from dmarm.canfd.CanWorker import JOINTS, ForceMode, Snapshot
from dmarm.control.Robot_UR import Robot_UR
from .SlaveTorque import TorqueEstimate
from .UdpClass import SlaveFrame
from .UdpProtocol import FeedbackTiming, HEADER, MASTER


def joint_columns(side, quantity):
    return tuple(f"{side}_j{n}_{quantity}" for n in JOINTS)


MOTOR_NAMES = (*[f"j{n}" for n in JOINTS], "gripper")
MOTOR_FIELDS = ("position_rad", "velocity_rad_s", "torque_nm", "status",
                "position_code", "velocity_code", "torque_code", "position_velocity_rad_s",
                "position_velocity_weight", "rx_timestamp_us", "vmax_rad_s", "selected_velocity_rad_s")
SLAVE_JOINT_FIELDS = (
    ("q", "q_rad"), ("dq", "dq_rad_s"), ("ddq", "ddq_rad_s2"),
    ("q_ref", "q_ref_rad"), ("dq_ref", "dq_ref_rad_s"),
    ("q_source", "q_source_rad"), ("dq_source", "dq_source_rad_s"),
    ("command_torque", "command_torque_nm"), ("measured_torque", "measured_torque_nm"),
    ("raw_torque", "raw_torque_nm"),
)
SLAVE_COLUMNS = (
    "slave_received_unix_s", "slave_generation", "slave_reference_source", "slave_teleop_state",
    *(name for _, field in SLAVE_JOINT_FIELDS for name in joint_columns("slave", field)),
    "slave_gripper_open", "slave_gripper_current_raw", "slave_gripper_position_raw",
)
MASTER_COLUMNS = (
    "master_can_cycle", "master_feedback_max_age_ms", "master_force_feedback_on", "master_torque_replay_on",
    *joint_columns("master", "q_rad"), "master_udp_mode", "master_udp_grip_1", "master_udp_grip_2", "master_udp_grip_3",
    *joint_columns("master", "dq_rad_s"), *joint_columns("master", "filtered_velocity_error_rad_s"),
    *joint_columns("master", "local_damping_nm"),
    "master_prediction_enabled", "master_prediction_ready", "master_prediction_observation_age_ms",
    "master_prediction_slave_received_unix_s",
    *joint_columns("master", "prediction_weight"),
    *joint_columns("master", "predicted_slave_q_rad"), *joint_columns("master", "predicted_slave_dq_rad_s"),
    *joint_columns("master", "prediction_position_error_rad"),
    *joint_columns("master", "prediction_filtered_velocity_error_rad_s"),
    *joint_columns("master", "original_feedback_nm"), *joint_columns("master", "predicted_feedback_nm"),
    *joint_columns("master", "weighted_feedback_nm"), *joint_columns("master", "unconstrained_weighted_feedback_nm"),
    *(f"master_{name}_motor_{field}" for name in MOTOR_NAMES for field in MOTOR_FIELDS), "master_gripper_force_n",
    *(f"master_j{n}_{field}" for n in JOINTS for field in ("mit_command_nm", "pv_command_rad")),
)
TIMING_COLUMNS = (*FeedbackTiming._fields, "t4_us")
ESTIMATE_COLUMNS = ("torque_estimate_tick_us", "torque_estimate_fb_seq", *joint_columns("slave", "external_torque_nm"))
HYBRID_COLUMNS = (
    "hybrid_estimate_tick_us", "hybrid_fb_seq",
    *(name for field in ("source_tracking_error_rad", "source_tracking_rate_rad_s", "hybrid_impedance_weight",
                         "hybrid_replay_nm", "hybrid_impedance_nm", "hybrid_release_gain", "hybrid_candidate_nm")
      for name in joint_columns("master", field)),
)
ENERGY_COLUMNS = (
    "energy_command_seq", "energy_estimate_tick_us", "energy_shadow", "energy_rounds", "energy_limited_rounds",
    "energy_balance_j", "energy_scale", "energy_booked_work_j", "energy_removed_work_j",
    *joint_columns("master", "energy_requested_nm"), *joint_columns("master", "energy_output_nm"),
)
CSV_COLUMNS = ("time_unix_s", "elapsed_s", *MASTER_COLUMNS, *SLAVE_COLUMNS, *TIMING_COLUMNS,
               *ESTIMATE_COLUMNS, "torque_estimate_status", *HYBRID_COLUMNS, *ENERGY_COLUMNS)


class TeleopSample(NamedTuple):
    sampled_at: float
    wall_time: float
    state: Snapshot | None
    payload: bytes | None
    slave: SlaveFrame | None
    estimate: TorqueEstimate | None = None
    torque_status: int | None = None

    def master_motion(self, motors):
        if self.payload is not None:
            # 本拍发过命令时，保留实际发布的 DH 关节角、速度和限幅后的夹钳命令。
            return MASTER.unpack(self.payload)
        # 手动采样可只有部分电机回包，各轴独立换算，四个 UDP 命令字段留空。
        q, dq = [None] * len(JOINTS), [None] * len(JOINTS)
        for i, ((_, fb), ratio) in enumerate(zip(motors, Robot_UR.ratio)):
            if fb is not None:
                q[i] = Robot_UR.wrap(fb.position / ratio)
                dq[i] = fb.velocity / ratio
        return (*q, None, None, None, None, *dq)

    def master_values(self):
        state = self.state
        if state is None or not state.opened or state.faulted:
            return (None,) * len(MASTER_COLUMNS)
        age_ms = (self.sampled_at - state.feedback_at) * 1000 if state.feedback_at else None
        row = [state.cycles, age_ms, int(state.force_mode is ForceMode.IMPEDANCE),
               int(state.force_mode is ForceMode.REPLAY), *self.master_motion(state.motors)]
        velocity_error = state.filtered_velocity_error if self.slave is not None and self.slave.has_motion else None
        row.extend(velocity_error if velocity_error is not None else (None,) * len(JOINTS))
        row.extend(state.local_damping_torque if state.local_damping_torque is not None else (None,) * len(JOINTS))
        prediction = state.prediction
        row.extend((int(state.force_prediction_enabled), int(prediction is not None)))
        if prediction is None:
            row.extend((None, None))
        else:
            row.extend(((self.sampled_at - prediction.sampled_at) * 1000, prediction.slave_received_unix_s))
        row.extend(state.force_prediction_weight if state.force_prediction_weight is not None else (None,) * len(JOINTS))
        if prediction is None:
            row.extend((None,) * (8 * len(JOINTS)))
        else:
            damping = state.local_damping_torque
            row.extend((*prediction.q, *prediction.dq, *prediction.position_error, *prediction.velocity_error,
                        *prediction.candidate_torque(prediction.raw_position_error, damping),
                        *prediction.candidate_torque(prediction.position_error, damping), *prediction.weighted_torque,
                        *prediction.candidate_torque(prediction.weighted_position_error, damping)))
        for _, fb in state.motors:
            if fb is None:
                row.extend((None,) * len(MOTOR_FIELDS))
            else:
                row.extend((fb.position, fb.frame_velocity, fb.torque, fb.status,
                            fb.position_code, fb.velocity_code, fb.torque_code, fb.position_velocity,
                            fb.position_velocity_weight, fb.rx_timestamp_us, fb.vmax, fb.velocity))
        grip = state.motors[6][1]
        row.append(grip.grip_force if grip is not None else None)
        for (mode, _), command in zip(state.motors, state.commands):
            row.extend((command if mode == "MIT" else None, command if mode == "PV" else None))
        return row

    def csv_row(self, started_at):
        frame = self.slave
        row = [self.wall_time, self.sampled_at - started_at, *self.master_values()]
        if frame is None:
            row.extend((None,) * (len(SLAVE_COLUMNS) + len(TIMING_COLUMNS)))
        else:
            row.extend((frame.wall_time, frame.generation, frame.reference_source, frame.teleop_state))
            for attr, _ in SLAVE_JOINT_FIELDS:
                row.extend(getattr(frame, attr))
            row.extend((*frame.grip, *frame.timing, frame.t4_us))
        if self.estimate is None:
            row.extend((None,) * len(ESTIMATE_COLUMNS))
        else:
            row.extend((self.estimate.tick_us, self.estimate.fb_seq, *self.estimate.values))
        row.append(int(self.torque_status) if self.torque_status is not None else None)
        state = self.state
        hybrid = state.hybrid if state is not None and state.streaming and not state.faulted else None
        if hybrid is None:
            row.extend((None,) * len(HYBRID_COLUMNS))
        else:
            row.extend((hybrid.tick_us, hybrid.fb_seq, *hybrid.tracking.error, *hybrid.tracking.error_rate,
                        *hybrid.tracking.weight, *hybrid.replay, *hybrid.spring_damping,
                        *hybrid.release_gain, *hybrid.torque))
        energy = state.energy if state is not None and state.streaming and not state.faulted else None
        if energy is None:
            row.extend((None,) * len(ENERGY_COLUMNS))
        else:
            row.extend((energy.sequence, energy.estimate_tick_us, int(energy.shadow),
                        energy.rounds, energy.limited_rounds, energy.balance_j, energy.scale,
                        energy.booked_work_j, energy.removed_work_j,
                        *(Robot_UR.ratio * energy.requested_feedback), *(Robot_UR.ratio * energy.feedback_torques)))
        return ["NULL" if value is None else value for value in row]


class TeleopLog(Thread):
    _SHUTDOWN = object()

    def __init__(self, directory, report, report_error):
        super().__init__(name="DMArm-Teleop-Log")
        self.directory = directory
        self.report = report
        self.report_error = report_error
        self.samples = SimpleQueue()
        self.first_sample = None

    def record(self, state, packet, slave, estimate=None, torque_status=None):
        payload = packet[len(HEADER):len(HEADER) + MASTER.size] if packet is not None else None
        sample = TeleopSample(perf_counter(), time(), state, payload, slave, estimate, torque_status)
        if self.first_sample is None:
            self.first_sample = sample
        self.samples.put(sample)

    def end_session(self):
        if self.first_sample is not None:
            self.samples.put(None)
            self.first_sample = None

    def close(self):
        self.end_session()
        self.samples.put(self._SHUTDOWN)
        self.join()

    def run(self):
        for first in iter(self.samples.get, self._SHUTDOWN):
            remaining = iter(self.samples.get, None)
            stamp = datetime.fromtimestamp(first.wall_time).strftime("%Y%m%d_%H%M%S_%f")
            path = self.directory / f"teleop_{stamp}.csv"
            try:
                self.directory.mkdir(exist_ok=True)
                with path.open("x", encoding="utf-8-sig", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(CSV_COLUMNS)
                    self.report(f"开始记录遥操作：{path}")
                    for sample in chain((first,), remaining):
                        writer.writerow(sample.csv_row(first.sampled_at))
            except OSError as error:
                self.report_error(first, f"本次遥操作日志写入失败：{path}，{error}")
                # 本次失败只提示一次，消费至该段末尾后再处理下一次遥操作。
                for _ in remaining:
                    pass
            else:
                self.report(f"遥操作日志已保存：{path}")
