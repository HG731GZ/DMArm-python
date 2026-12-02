"""以中心姿态的带倍率重力力矩为基准，逐拍检测正反向启动。"""

import csv
from dataclasses import dataclass
from math import ceil, degrees, floor, isfinite, radians
from pathlib import Path

from dmarm.control.Robot_UR import Robot_UR
from GravityCalibration.poses import MEASURE_AXES


# 参数窗口、采集快照共用显示单位，控制内部的角和角速度使用弧度。
PARAMETER_UNITS = {
    "pv_speed": "°/s", "approach_speed": "°/s", "approach_accel": "°/s²",
    "step_time": "s", "approach_factor": "×", "approach_extra": "s", "enable_error": "°",
    "position_tolerance": "°", "settle_time": "s", "still_speed": "°/s", "pv_span": "°",
    "settle_factor": "×", "settle_extra": "s", "baseline_time": "s", "baseline_timeout": "s",
    "baseline_speed": "°/s", "baseline_span": "°", "onset_time": "s", "onset_travel": "°",
    "reverse_travel": "°", "match_tolerance": "°", "speed_limit": "°/s",
}


@dataclass(frozen=True)
class SweepSettings:
    pv_speed: float
    settle_time: float
    position_tolerance: float
    still_speed: float
    baseline_time: float
    baseline_timeout: float
    onset_time: float
    onset_travel: float
    speed_limit: float
    correction_bounds: tuple
    approach_speed: float = radians(8)
    approach_accel: float = radians(20)
    step_time: float = 0.05
    approach_factor: float = 2.
    approach_extra: float = 12.
    enable_error: float = radians(0.5)
    pv_span: float = radians(0.4)
    settle_factor: float = 2.
    settle_extra: float = 5.
    baseline_speed: float = radians(0.4)
    baseline_span: float = radians(0.1)
    reverse_travel: float = radians(0.1)
    match_tolerance: float = radians(0.4)

    def validate(self):
        if not (isfinite(self.approach_accel) and self.approach_accel > 0 and 0 < self.approach_speed):
            raise ValueError("PV 规划峰值速度和加速度须为正数")
        if self.approach_speed > self.pv_speed:
            raise ValueError("同步接近速度不能超过 PV 指令速度上限")
        if self.baseline_time >= self.baseline_timeout:
            raise ValueError("MIT 基准等待上限须大于连续停稳窗口")


@dataclass(frozen=True)
class SweepPlan:
    center: tuple
    axes: tuple
    rate: float
    onset_speed: float
    max_deviation: float
    role: str

    def validate(self, motors, settings):
        if len(self.center) != 6 or not all(map(isfinite, self.center)):
            raise ValueError("中心姿态需要六个有限 DH 角")
        if not self.axes or not set(self.axes).issubset(MEASURE_AXES) or self.role not in ("fit", "validation"):
            raise ValueError("请选择 J2～J5 中的采集轴及数据用途")
        if not (isfinite(self.rate) and self.rate > 0 and 0 < self.onset_speed < settings.speed_limit
                and isfinite(self.max_deviation) and self.max_deviation > settings.onset_travel):
            raise ValueError("请核对扫力矩速率、启动速度和中心偏差保护")
        if settings.baseline_speed >= self.onset_speed:
            raise ValueError("MIT 基准停稳速度须低于启动检测速度")
        for n, angle in enumerate(self.center, 1):
            ratio = abs(Robot_UR.ratio[n - 1])
            margin = self.max_deviation if n in self.axes else 0
            if (abs(angle) + margin) * ratio >= motors[n].max_position:
                raise ValueError(f"J{n} 中心或保护边界超出回读位置量程")
            if settings.pv_speed * ratio > motors[n].max_velocity:
                raise ValueError(f"J{n} PV 限速超出回读速度量程")


class ScanStopped(Exception):
    """中止本次测量并按实测角锁回 PV。"""


class SweepDrive:
    def __init__(self, node, sign, base, start_q, plan, settings, motor, match_q=None):
        self.node, self.i, self.sign = node, node - 1, sign
        self.base, self.start_q, self.plan, self.cfg = base, start_q, plan, settings
        self.ratio = Robot_UR.ratio[self.i]
        lo, hi = settings.correction_bounds[self.i]
        # 对允许区间向内取整，避免编码时减去一个最低有效位后越过负向限额。
        lower, upper = sorted(((base + lo) / self.ratio, (base + hi) / self.ratio))
        low_code = max(motor.min_torque_code, ceil(motor.torque_scale(lower)))
        high_code = min(motor.max_torque_code, floor(motor.torque_scale(upper)))
        lower, upper = sorted((motor.torque_value(low_code) * self.ratio, motor.torque_value(high_code) * self.ratio))
        self.span = upper - base if sign > 0 else base - lower
        if low_code > high_code or not lower <= base <= upper or self.span <= 0:
            raise ScanStopped(f"J{node} 带倍率重力基准超出可用力矩")
        self.started = self.stable_since = self.ramp_started = self.onset_at = None
        self.match_q = match_q
        self.previous_q = self.start_q[self.i]
        self.motion_sample = self.result = None
        self.overspeed_stop = False

    def motor_torque(self, stamp):
        if self.started is None:
            self.started = stamp
        self.ramp_time = 0. if self.ramp_started is None else max(0., stamp - self.ramp_started)
        offset = min(self.span, self.plan.rate * self.ramp_time)
        return (self.base + self.sign * offset) / self.ratio

    def observe(self, sample, stamp, motor_command):
        fb = sample.feedback[self.i]
        q, v = fb.position / self.ratio, fb.velocity / self.ratio
        travel = q - self.start_q[self.i]
        if abs(q - self.plan.center[self.i]) > self.plan.max_deviation:
            raise ScanStopped(f"J{self.node} 中心偏差保护，角度 {degrees(q):.2f}°，"
                              f"速度 {degrees(v):.2f}°/s，指令 {motor_command:+.3f} N·m（电机侧）")
        moving = self.sign * v >= self.plan.onset_speed and self.sign * (q - self.previous_q) >= 0
        if abs(v) > self.cfg.speed_limit:
            # 只取超速之前已满足同向速度和位移的采样点，触发拍专用于保护。
            self.overspeed_stop = True
            if self.ramp_started is not None and moving and self.motion_sample is not None:
                self.finish(self.motion_sample, v)
            return
        if self.ramp_started is None:
            # 换模后允许短暂位移。低速与编码器位置稳定必须覆盖同一个连续窗口。
            if abs(v) > self.cfg.baseline_speed:
                self.stable_since = None
            else:
                if self.stable_since is None:
                    self.stable_since, self.low_q, self.high_q = stamp, q, q
                self.low_q, self.high_q = min(self.low_q, q), max(self.high_q, q)
                if self.high_q - self.low_q > self.cfg.baseline_span:
                    self.stable_since, self.low_q, self.high_q = stamp, q, q
                if stamp - self.stable_since >= self.cfg.baseline_time:
                    self.start_q = tuple(f.position / r for f, r in zip(sample.feedback, Robot_UR.ratio))
                    if self.match_q is not None and any(abs(a - b) > self.cfg.match_tolerance
                                                        for a, b in zip(self.start_q, self.match_q)):
                        raise ScanStopped(f"J{self.node} 两侧 MIT 实测起点之差超过配对容差 {degrees(self.cfg.match_tolerance):.2f}°")
                    self.previous_q, self.ramp_started = q, stamp
                    return
            if stamp - self.started >= self.cfg.baseline_timeout:
                raise ScanStopped(f"J{self.node} 基准力矩 {self.base:+.3f} N·m 下未停稳，"
                                  f"位移 {degrees(travel):+.3f}°，速度 {degrees(v):+.2f}°/s")
            return
        elif self.sign * travel < -self.cfg.reverse_travel:
            raise ScanStopped(f"J{self.node} 出现反向位移 {degrees(travel):+.3f}°")
        elif moving:
            if self.onset_at is None:
                self.onset_at, self.onset_q = stamp, self.previous_q
            if (stamp > self.onset_at and self.sign * (q - self.onset_q) >= self.cfg.onset_travel
                    and self.sign * travel >= self.cfg.onset_travel):
                point = (stamp, q, v, motor_command, fb.torque)
                if self.motion_sample is None:
                    self.motion_sample = point
                if stamp - self.onset_at >= self.cfg.onset_time:
                    self.finish(point, v)
                    return
        else:
            self.onset_at = self.motion_sample = None
        self.previous_q = q
        limit_dwell = max(self.cfg.onset_time, self.cfg.onset_travel / self.plan.onset_speed)
        if self.ramp_time >= self.span / self.plan.rate + limit_dwell:
            raise ScanStopped(f"J{self.node} 达到扫力矩限额仍未确认启动，指令 {motor_command:+.3f} N·m（电机侧）")

    def finish(self, point, stop_velocity):
        stamp, q, velocity, command, feedback = point
        self.result = (self.node, self.plan.role, self.sign, *self.start_q, self.base, self.plan.rate,
                       self.plan.onset_speed, self.cfg.match_tolerance, int(self.overspeed_stop), stop_velocity,
                       stamp - self.started, q, velocity, command, feedback, command * self.ratio)


Q_COLUMNS = tuple(f"j{j}_q_rad" for j in range(1, 7))
SCAN_COLUMNS = ("axis", "role", "direction", *Q_COLUMNS, "base_joint_nm", "rate_nm_s", "onset_speed_rad_s",
                "match_tolerance_rad", "overspeed_stop", "stop_velocity_rad_s", "elapsed_s", "trigger_q_rad", "joint_velocity_rad_s", "command_motor_nm", "feedback_motor_nm",
                "onset_joint_nm", "midpoint_joint_nm")


def save_scan(path: Path, rows):
    """正反两侧均完成并锁回 PV 后原子发布。"""
    pending = path.with_suffix(".partial")
    with pending.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SCAN_COLUMNS)
        writer.writerows(rows)
    pending.rename(path)
