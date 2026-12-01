"""重力标定的单轴轨迹、主端力矩控制和逐轮记录格式。"""

import csv
from dataclasses import dataclass
from math import degrees, isfinite
from pathlib import Path

from dmarm.control.Robot_UR import Robot_UR


@dataclass(frozen=True)
class SweepSettings:
    pv_speed: float
    settle_time: float
    position_tolerance: float
    still_speed: float
    ramp_time: float
    kp: tuple
    ki: tuple
    kd: tuple
    correction_limit: tuple


@dataclass(frozen=True)
class SweepPlan:
    center: tuple
    axes: tuple
    half_span: float
    speed: float
    max_deviation: float
    role: str

    def validate(self, motors, settings):
        if len(self.center) != 6 or not all(map(isfinite, self.center)):
            raise ValueError("中心姿态需要六个有限 DH 角")
        if not self.axes or not set(self.axes) <= set(range(2, 7)) or self.role not in ("fit", "validation"):
            raise ValueError("请选择 J2～J6 中的采集轴及数据用途")
        if not isfinite(self.max_deviation) or self.max_deviation <= 0:
            raise ValueError("被测轴偏差阈值须为有限正角度")
        if not (isfinite(self.half_span) and isfinite(self.speed) and self.speed > 0
                and self.half_span > self.speed * settings.ramp_time):
            raise ValueError("往返行程过短，须为加减速及匀速采样留出空间")
        for node, angle in enumerate(self.center, 1):
            margin = self.half_span if node in self.axes else 0.
            ratio = abs(Robot_UR.ratio[node - 1])
            if (abs(angle) + margin) * ratio >= motors[node].max_position:
                raise ValueError(f"J{node} 中心或往返端点超出回读的位置量程")
            if max(settings.pv_speed, self.speed) * ratio > motors[node].max_velocity:
                raise ValueError(f"J{node} 目标速度超过回读的速度量程")


class ScanStopped(Exception):
    """可在已知模式下结束运动并回到原位 PV 的采集终止条件。"""


class AxisDeviation(ScanStopped):
    """被测轴在当前反馈时刻超过轨迹角偏差阈值。"""


class SweepDrive:
    """驱动器 Kp、Kd 均为零。跟踪修正和原重力前馈合并为单一 MIT 力矩。"""

    def __init__(self, node, plan, settings, output_limit):
        self.node = node
        self.i = node - 1
        self.plan = plan
        self.settings = settings
        self.output_limit = output_limit
        self.leg_time = 2 * plan.half_span / plan.speed + settings.ramp_time
        self.started = self.previous = None
        self.integral = 0.
        self.finished = False

    def reference(self, elapsed):
        """梯形速度往返，在两端以零参考速度连续交接。"""
        ramp, speed, length = self.settings.ramp_time, self.plan.speed, 2 * self.plan.half_span
        direction = 1 if elapsed < self.leg_time else -1
        t = elapsed if direction == 1 else min(elapsed - self.leg_time, self.leg_time)
        cruise = ramp <= t <= self.leg_time - ramp
        if t < ramp:
            velocity = speed * t / ramp
            travel = 0.5 * velocity * t
        elif cruise:
            velocity = speed
            travel = (t - 0.5 * ramp) * speed
        else:
            remaining = self.leg_time - t
            velocity = speed * remaining / ramp
            travel = length - 0.5 * velocity * remaining
        low = self.plan.center[self.i] - self.plan.half_span
        pos = low + (travel if direction == 1 else length - travel)
        return pos, direction * velocity, direction, cruise

    def check_feedback(self, feedback, target):
        """按被测轴连续 DH 角与同一时刻的轨迹比较，保留 J3 传动方向。"""
        ratio = Robot_UR.ratio[self.i]
        position, velocity = feedback.position / ratio, feedback.velocity / ratio
        deviation = abs(position - target)
        if deviation > self.plan.max_deviation:
            raise AxisDeviation(f"J{self.node} 偏差保护触发，目标 {degrees(target):.2f}°，"
                                f"实测 {degrees(position):.2f}°，偏差 {degrees(deviation):.2f}°"
                                f"（阈值 {degrees(self.plan.max_deviation):g}°）")
        if abs(velocity) > max(3 * self.plan.speed, 3 * self.settings.still_speed):
            raise ScanStopped(f"J{self.node} 实测速度 {degrees(velocity):.2f}°/s 超限")
        return target - position, velocity

    def motor_torque(self, feedback, sampled_at, gravity):
        cfg, i = self.settings, self.i
        if self.started is None:
            self.started = self.previous = sampled_at
        elapsed, dt = sampled_at - self.started, sampled_at - self.previous
        self.previous = sampled_at
        target, velocity, direction, cruise = self.reference(elapsed)
        ratio = Robot_UR.ratio[i]
        error, actual_v = self.check_feedback(feedback, target)
        base = gravity * ratio
        limit = self.output_limit * abs(ratio)
        lower = max(-cfg.correction_limit[i], -limit - base)
        upper = min(cfg.correction_limit[i], limit - base)
        if lower >= upper:
            raise ScanStopped(f"J{self.node} 重力前馈已超出可用力矩")
        integral = self.integral + cfg.ki[i] * error * dt
        demand = cfg.kp[i] * error + cfg.kd[i] * (velocity - actual_v) + integral
        correction = max(lower, min(upper, demand))
        clipped = demand <= lower or demand >= upper
        if not clipped or error * (demand - correction) <= 0:
            self.integral = integral
        self.phase = (direction, int(cruise), target, velocity, int(clipped))
        self.finished = elapsed >= 2 * self.leg_time
        return (base + correction) / ratio


Q_COLUMNS = tuple(f"j{j}_q_rad" for j in range(1, 7))
SCAN_COLUMNS = ("can_cycle", "command_sequence", "elapsed_s", "axis", "role", "direction", "cruise",
                "target_rad", "target_velocity_rad_s", "limited", *Q_COLUMNS,
                "joint_velocity_rad_s", "command_motor_nm", "feedback_motor_nm")


def save_scan(path: Path, rows):
    """仅发布已结束往返且确认锁回 PV 的整轴记录。"""
    pending = path.with_suffix(".partial")
    with pending.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(SCAN_COLUMNS)
        writer.writerows(rows)
    pending.rename(path)
