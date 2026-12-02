"""独立标定工作线程，复用主端的 CAN FD 使能、周期确认和模式交接。"""

from contextlib import contextmanager
import csv
import json
from math import degrees

from dmarm.canfd.CanWorker import JOINTS, CanWorker
from dmarm.control.Robot_UR import Robot_UR
from .capture import capture_gravity
from .sweep import PARAMETER_UNITS, ScanStopped


class CalibrationWorker(CanWorker):
    managed_nodes = JOINTS
    managed_name = "六轴"

    def __init__(self, bus, arm_model, gravity_gain, settings, queued_cycles):
        self.settings = settings
        self.arm_model = arm_model
        self.gravity_data = arm_model.model.createData()
        self.gravity_gain = gravity_gain
        self.drive = self.trace = None
        self.phase = ""
        super().__init__(bus, False, settings.pv_speed, 0.1, queued_cycles=queued_cycles,
                         force_feedback_max_age=bus.command_max_age, friction=None, limits_warning=None)

    @staticmethod
    def can_start_pv(state):
        return (state.opened and not state.streaming and state.coherent and not state.faulted
                and not state.uncertain and (state.verified.issuperset(JOINTS) or state.owned.issuperset(JOINTS)))

    def dispatch(self, action, nodes):
        if action == "gravity_scan":
            capture_gravity(self, *nodes)
        elif action == "enable":
            if not self.can_start_pv(self.state):
                self.report("启动 PV 持位前须完成六轴模式及使能状态回读")
                return
            if nodes:
                self.speed_limit = nodes[0]
            self.start_pv()
        else:
            super().dispatch(action, nodes)

    def start_pv(self):
        switching = tuple(n for n in JOINTS if self.bus.motors[n].mode != 2)
        if self.owned:
            self.change_running_mode(switching, 2)
        else:
            if switching:
                self.switch_mode(2, switching)
            self.enable(JOINTS)
        # 从失能启动及接管已使能设备时，均在启动周期的状态回读中重新锁存六轴实测角。
        self.targets.clear()
        self.start_cycles()
        self.cycle()
        self.report("六轴已在实测位置 PV 持位，可以采集")

    @contextmanager
    def record_pose(self, path, plan):
        """按确认批次写本姿态轨迹，异常退出同样保留已记录的反馈。"""
        if path is None:
            yield
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            snapshot = {}
            for key, unit in PARAMETER_UNITS.items():
                value = getattr(self.settings, key)
                snapshot[f"{key} ({unit})"] = degrees(value) if unit.startswith("°") else value
            snapshot.update(axes=plan.axes, center_dh_deg=list(map(degrees, plan.center)), role=plan.role,
                            rate_nm_s=plan.rate, onset_speed_deg_s=degrees(plan.onset_speed),
                            max_deviation_deg=degrees(plan.max_deviation), gravity_gain=self.gravity_gain,
                            correction_bounds_nm=self.settings.correction_bounds, queued_cycles=self.queued_cycles,
                            velocity_correction=self.bus.motors[2].apply_velocity_correction)
            metadata = path.with_name(path.stem.replace("trace", "parameters", 1) + ".json")
            pending = metadata.with_suffix(".partial")
            with pending.open("x", encoding="utf-8") as stream:
                json.dump(snapshot, stream, ensure_ascii=False, indent=2)
            pending.rename(metadata)
            stream = path.open("x", encoding="utf-8-sig", newline="")
        except OSError as error:
            raise ScanStopped(f"无法创建采集记录：{error}") from error
        with stream:
            self.trace = csv.writer(stream)
            try:
                fields = ("mode", "pv_target_rad", "mit_command_nm", "dh_deg", "dh_deg_s", "feedback_motor_nm")
                self.trace.writerow(("cycle", "command_sequence", "feedback_time_s", "phase", "axis", "direction",
                                     "base_joint_nm", "ramp_time_s", *(f"j{n}_{field}" for n in JOINTS for field in fields)))
                yield
            finally:
                self.trace = None

    def record_cycle(self, drive):
        phase = self.phase
        if drive:
            phase = "MIT 基准停稳" if drive.ramp_started is None else "MIT 扫力矩"
        stamp = self.joint_sample.times[drive.i] if drive else self.joint_sample.sampled_at
        row = [self.bus.cycles, self.bus.confirmed.sequence, stamp, phase, drive.node if drive else "",
               drive.sign if drive else "", drive.base if drive else "", drive.ramp_time if drive else ""]
        for n, fb, ratio in zip(JOINTS, self.joint_sample.feedback, Robot_UR.ratio):
            mode = self.bus.motors[n].mode
            cmd = self.commands[n]
            row.extend((mode, cmd if mode == 2 else "", cmd if mode == 1 else "",
                        degrees(fb.position / ratio), degrees(fb.velocity / ratio), fb.torque))
        try:
            self.trace.writerow(row)
        except OSError as error:
            raise ScanStopped(f"逐拍轨迹写入失败：{error}") from error

    def can_close(self):
        with self.cv:
            return not (self.owned or self.uncertain or self.streaming or self.current or self.pending)

    def cycle(self, *, include_friction=False):
        """被测轴使用纯力矩模式，按确认批次关联实际发送指令和反馈。"""
        sampled_at = self.refresh_cycle_feedback()
        drive = self.drive
        motor = self.bus.motors[drive.node] if drive is not None else None
        measuring = motor is not None and motor.mode == 1
        if measuring:
            torque = drive.motor_torque(motor.feedback_at)
            self.targets[drive.node] = motor.command_id, motor.encode_mit(0, 0, torque, 0, 0)
        self.transmit_cycle(sampled_at, sampled_at + self.bus.command_max_age, wait_applied=bool(self.current))
        if self.trace is not None:
            self.record_cycle(drive if measuring else None)
        if measuring:
            waiting = drive.ramp_started is None
            drive.observe(self.joint_sample, motor.feedback_at, self.commands[drive.node])
            if waiting and drive.ramp_started is not None:
                self.report(f"J{drive.node} 基准力矩下已连续停稳，扫力矩起点 {degrees(drive.start_q[drive.i]):+.3f}°")
