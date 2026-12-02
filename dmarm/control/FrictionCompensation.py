"""六轴近零速运动判向、起动助力和逐轴参数保存。"""

from dataclasses import asdict, dataclass
import json
from math import copysign, isfinite
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from dmarm.canfd.DMMotor import LIMITS, MOTOR_MODELS
from .Robot_UR import Robot_UR


@dataclass(frozen=True)
class JointFriction:
    stiction_nm: float
    min_speed_rad_s: float
    max_speed_rad_s: float
    reversal_gain: float = 1.0  # 旧参数文件没有此项时沿用原低速力矩。
    start_travel_rad: float = 0.010  # 旧参数文件沿用原先六轴共用的起动退出角位移，单位 rad。

    def validate(self, node):
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError(f"J{node} 摩擦参数须为非负有限数")
        if self.start_travel_rad <= 0:
            raise ValueError(f"J{node} 起动退出角位移须大于 0 rad")
        _, speed_limit, torque_limit = LIMITS[MOTOR_MODELS[node - 1]]
        if not self.min_speed_rad_s < self.max_speed_rad_s <= speed_limit:
            raise ValueError(f"J{node} 速度窗口须满足 0 ≤ 下限 < 上限 ≤ {speed_limit:g} rad/s")
        if max(self.stiction_nm, self.stiction_nm * self.reversal_gain) > torque_limit:
            raise ValueError(f"J{node} 起动力矩及乘换向倍率后的力矩均须 ≤ {torque_limit:g} N·m")

    @property
    def speed_edge_rad_s(self):
        """速度窗两端的过渡带宽，也用作确认减速的速度回差。"""
        return 0.1 * (self.max_speed_rad_s - self.min_speed_rad_s)

    def torque_and_gain(self, velocity, start_weight, reversing):
        """返回本拍的关节起动助力和乘在 Tₛ 上的倍率。"""
        speed = abs(velocity)
        if not start_weight or self.stiction_nm == 0 or not self.min_speed_rad_s < speed < self.max_speed_rad_s:
            return 0.0, 0.0
        edge = self.speed_edge_rad_s
        x = min(1.0, (speed - self.min_speed_rad_s) / edge, (self.max_speed_rad_s - speed) / edge)
        weight = x * x * (3 - 2 * x)
        reversal_gain = 1.0 + (self.reversal_gain - 1.0) * start_weight if reversing else 1.0
        gain = weight * start_weight * reversal_gain
        return copysign(self.stiction_nm * gain, velocity), gain


class FrictionSettings:
    """保存界面提交的六轴参数，以及常规运行和单轴调参各自的补偿开关。"""

    def __init__(self, path):
        self.path = Path(path)
        self.enabled = False  # 主窗口的常规运行开关，打开调参窗口时关闭。
        self.tuning_enabled = False  # 调试轴交接时开启，随后由调参窗口复选框控制。
        with self.path.open(encoding="utf-8") as source:
            records = json.load(source)
        keys = tuple(f"J{i}" for i in range(1, 7))
        if not isinstance(records, dict) or records.keys() != set(keys):
            raise ValueError("摩擦参数文件须包含 J1～J6 六组参数")
        axes = []
        for node, key in enumerate(keys, 1):
            params = records[key]
            if not isinstance(params, dict):
                raise ValueError(f"{key} 摩擦参数须为 JSON 对象")
            # 旧调参文件保留起动参数，两个已取消的随速字段在下次保存时自然移除。
            params.pop("velocity_gain_nm_s_per_rad", None)
            params.pop("velocity_limit_nm", None)
            try:
                axis = JointFriction(**params)
            except TypeError as error:
                raise ValueError(f"{key} 摩擦参数字段错误：{error}") from error
            axis.validate(node)
            axes.append(axis)
        self.axes = tuple(axes)

    def save_axis(self, node, axis):
        axis.validate(node)
        index = node - 1
        if self.axes[index] == axis:
            return
        axes = self.axes[:index] + (axis,) + self.axes[index + 1:]
        records = {f"J{i}": asdict(value) for i, value in enumerate(axes, 1)}
        data = json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        # 同目录原子替换成功后才交给控制线程，写盘失败时继续使用原参数。
        temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=self.path.parent,
                                  prefix=self.path.name + ".", suffix=".tmp", delete=False)
        try:
            with temp:
                temp.write(data)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, self.path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        self.axes = axes


@dataclass
class JointMotion:
    """每轴只在停稳后或确认反向时开启一次起动助力。"""

    rest_time_s: float
    min_travel: float
    direction: int = 0
    start_armed: bool = False
    reference_rad: float | None = None  # 待起动时冻结的位置，运动中沿已确认方向更新到最远位置。
    start_rad: float | None = None
    start_reversed: bool = False
    start_progress: float = 0.0
    quiet_since: float | None = None
    quiet_position: float = 0.0
    peak_speed: float = 0.0
    pending_peak_velocity: float = 0.0  # 判向前本段净位移同向的速度峰值，保留符号。
    stiction_gain: float = 0.0

    def at_rest(self, position, quiet_sample, sampled_at):
        if not quiet_sample:
            self.quiet_since = None
            return False
        if self.quiet_since is None or abs(position - self.quiet_position) >= self.min_travel:
            self.quiet_since = sampled_at
            self.quiet_position = position
        return sampled_at - self.quiet_since >= self.rest_time_s

    def update_direction(self, position, velocity, below_rest_speed, sampled_at):
        """从停稳位置判起动、从运动极值判折返，返回本拍速度是否支持已确认的方向。"""
        if self.reference_rad is None:
            self.reference_rad = position
        travel = position - self.reference_rad
        advancing = not self.start_armed and self.direction * travel > 0
        if advancing:
            self.reference_rad = position
            travel = 0.0

        # 保留本段位移同向的峰值，能识别先超速再过位移门槛的减速段。回到参考位置即清除候选峰值。
        velocity_agrees = travel * velocity > 0
        reached_travel = abs(travel) >= self.min_travel
        if self.pending_peak_velocity * travel <= 0:
            self.pending_peak_velocity = 0.0
        if velocity_agrees and abs(velocity) > abs(self.pending_peak_velocity):
            self.pending_peak_velocity = velocity
        if reached_travel and velocity_agrees:
            direction = 1 if travel > 0 else -1
            self.start_reversed = direction == -self.direction
            # 接入已在运动的轴时只记录方向。停稳起动和已确认的折返各开启一次助力。
            self.start_rad = position if self.start_armed or self.start_reversed else None
            self.direction = direction
            self.reference_rad = position
            self.peak_speed = abs(self.pending_peak_velocity)
            self.pending_peak_velocity = 0.0
            self.start_progress = 0.0
            self.start_armed = False
            self.quiet_since = None
            return True

        # 慢推仍在刷新同向极值时，重新计停稳时间。停稳位置只在进入停稳的那一拍锁存。
        if self.at_rest(position, below_rest_speed and not advancing, sampled_at):
            if not self.start_armed:
                self.start_armed = True
                self.reference_rad = position
                self.start_rad = None
                self.start_reversed = False
            self.pending_peak_velocity = 0.0
            return False
        return not self.start_armed and not reached_travel and self.direction * velocity > 0

    def startup_weight(self, position, velocity, below_rest_speed, sampled_at, axis, opposing_feedback=False):
        if not self.update_direction(position, velocity, below_rest_speed, sampled_at) or self.start_rad is None:
            return 0.0

        # 行程走完或速度从峰值回落一个过渡带宽时，助力平滑退到零。码值抖动不会把进度倒回。
        speed = abs(velocity)
        self.peak_speed = max(self.peak_speed, speed)
        distance = self.direction * (self.reference_rad - self.start_rad)
        self.start_progress = max(self.start_progress, distance / axis.start_travel_rad,
                                  (self.peak_speed - speed) / axis.speed_edge_rad_s)
        # 反向力反馈立即结束本次助力，反馈随后过零也须等下一次起动或换向。
        if (opposing_feedback or self.peak_speed >= axis.max_speed_rad_s
                or speed <= axis.min_speed_rad_s < self.peak_speed or self.start_progress >= 1.0):
            self.start_rad = None
            return 0.0
        remaining = 1.0 - self.start_progress
        return remaining * remaining * (3.0 - 2.0 * remaining)


class FrictionCompensation:
    def __init__(self, settings, *, rest_time_s, min_travel_rad, rest_code_ranges):
        if not all(isfinite(v) and v > 0 for v in (rest_time_s, min_travel_rad)):
            raise ValueError("摩擦停稳时间和判向位移须为正的有限值")
        self.settings = settings
        self.rest_time_s = rest_time_s
        self.rest_code_ranges = rest_code_ranges
        self.motion = tuple(JointMotion(rest_time_s, min_travel_rad) for _ in settings.axes)
        self.last_sample_at = None
        self.joint_torques = (0.0,) * 6

    def reset(self):
        if self.last_sample_at is not None:
            self.last_sample_at = None
            self.motion = tuple(JointMotion(m.rest_time_s, m.min_travel) for m in self.motion)
            self.joint_torques = (0.0,) * 6

    def motor_torques(self, feedback, sampled_at, tuning_axis=None, *, force_torque=None):
        """按六轴反馈计算起动助力。force_torque 为本拍有效的电机侧阻抗力矩。"""
        if self.last_sample_at is not None and sampled_at - self.last_sample_at > self.rest_time_s:
            self.reset()
        self.last_sample_at = sampled_at
        axes = self.settings.axes
        torques = [0.0] * len(feedback)
        indices = range(len(feedback)) if tuning_axis is None else (tuning_axis - 1,)
        for i in indices:
            fb = feedback[i]
            ratio = Robot_UR.ratio[i]
            # 停稳使用死区置零前的码值，补偿使用控制器采信的速度。位置和速度均换到同一 DH 方向。
            low, high = self.rest_code_ranges[i]
            below_rest_speed = low <= fb.velocity_code <= high
            motor_velocity = fb.velocity
            velocity = motor_velocity / ratio
            axis = axes[i]
            motion = self.motion[i]
            # 在电机侧比较力矩与速度，J3 的反向传动也遵从同一判据。
            opposing_feedback = force_torque is not None and force_torque[i] * motor_velocity < 0
            weight = motion.startup_weight(fb.position / ratio, velocity, below_rest_speed, sampled_at,
                                           axis, opposing_feedback)
            torques[i], motion.stiction_gain = axis.torque_and_gain(velocity, weight, motion.start_reversed)
        self.joint_torques = tuple(torques)
        return np.asarray(self.joint_torques) / Robot_UR.ratio
