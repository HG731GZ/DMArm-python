"""六轴 UME 摩擦补偿、近零速运动判向和逐轴参数保存。"""

from collections import deque
from dataclasses import asdict, dataclass, field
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
    velocity_gain_nm_s_per_rad: float
    velocity_limit_nm: float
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
        if max(self.stiction_nm, self.stiction_nm * self.reversal_gain, self.velocity_limit_nm) > torque_limit:
            raise ValueError(f"J{node} 基础低速力矩、乘换向倍率后的低速力矩和随速项上限均须 ≤ {torque_limit:g} N·m")

    @property
    def speed_edge_rad_s(self):
        """速度窗两端的过渡带宽，也用作确认减速的速度回差。"""
        return 0.1 * (self.max_speed_rad_s - self.min_speed_rad_s)

    def torque_and_gain(self, velocity, start_weight, reversing):
        """返回关节摩擦力矩和本拍实际乘在 Tₛ 上的倍率。随速项独立计算。"""
        proportional = self.velocity_gain_nm_s_per_rad * velocity
        viscous = max(-self.velocity_limit_nm, min(self.velocity_limit_nm, proportional))
        speed = abs(velocity)
        if not start_weight or self.stiction_nm == 0 or not self.min_speed_rad_s < speed < self.max_speed_rad_s:
            return viscous, 0.0
        edge = self.speed_edge_rad_s
        x = min(1.0, (speed - self.min_speed_rad_s) / edge, (self.max_speed_rad_s - speed) / edge)
        weight = x * x * (3 - 2 * x)
        reversal_gain = 1.0 + (self.reversal_gain - 1.0) * start_weight if reversing else 1.0
        gain = weight * start_weight * reversal_gain
        return viscous + copysign(self.stiction_nm * gain, velocity), gain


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
        try:
            self.axes = tuple(JointFriction(**records[key]) for key in keys)
        except TypeError as error:
            raise ValueError(f"摩擦参数字段错误：{error}") from error
        for node, axis in enumerate(self.axes, 1):
            axis.validate(node)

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
    start_rad: float | None = None
    start_reversed: bool = False
    start_progress: float = 0.0
    quiet_since: float | None = None
    quiet_position: float = 0.0
    peak_speeds: dict[int, float] = field(default_factory=lambda: {-1: 0.0, 1: 0.0})
    stiction_gain: float = 0.0

    def at_rest(self, position, below_speed_limit, sampled_at):
        if not below_speed_limit:
            self.quiet_since = None
            return False
        if self.quiet_since is None or abs(position - self.quiet_position) >= self.min_travel:
            self.quiet_since = sampled_at
            self.quiet_position = position
        return sampled_at - self.quiet_since >= self.rest_time_s

    def startup_weight(self, position, travel, velocity, sampled_at, axis):
        speed = abs(velocity)
        if self.at_rest(position, speed <= axis.min_speed_rad_s, sampled_at):
            self.start_armed = True
            self.start_rad = None
            self.peak_speeds[1] = self.peak_speeds[-1] = 0.0
            return 0.0

        # 判向窗可能晚于速度越过上限。先记各方向的峰值，回窗时仍能识别减速段。
        direction = 1 if velocity > 0 else -1
        peak = max(self.peak_speeds[direction], speed)
        self.peak_speeds[direction] = peak
        if abs(travel) < self.min_travel or travel * velocity <= 0:
            self.start_rad = None
            return 0.0
        self.peak_speeds[-direction] = 0.0
        reversing = direction == -self.direction
        if self.start_armed or reversing:
            self.start_rad = position
            self.start_reversed = reversing
            self.start_progress = 0.0
            self.start_armed = False
        self.direction = direction
        if self.start_rad is None:
            return 0.0

        # 行程走完或速度从峰值回落一个过渡带宽时，助力平滑退到零。码值抖动不会把进度倒回。
        distance = direction * (position - self.start_rad)
        self.start_progress = max(self.start_progress, distance / axis.start_travel_rad,
                                  (peak - speed) / axis.speed_edge_rad_s)
        if peak >= axis.max_speed_rad_s or speed <= axis.min_speed_rad_s < peak or self.start_progress >= 1.0:
            self.start_rad = None
            return 0.0
        remaining = 1.0 - self.start_progress
        return remaining * remaining * (3.0 - 2.0 * remaining)


class FrictionCompensation:
    def __init__(self, settings, direction_window_s, min_travel_rad):
        if not all(isfinite(v) and v > 0 for v in (direction_window_s, min_travel_rad)):
            raise ValueError("摩擦判向时间窗和判向位移须为正的有限值")
        self.settings = settings
        self.window_s = direction_window_s
        self.motion = tuple(JointMotion(direction_window_s, min_travel_rad) for _ in settings.axes)
        self.history = deque()
        self.joint_torques = (0.0,) * 6

    def reset(self):
        if self.history:
            self.history.clear()
            self.motion = tuple(JointMotion(m.rest_time_s, m.min_travel) for m in self.motion)
            self.joint_torques = (0.0,) * 6

    def motor_torques(self, feedback, sampled_at, tuning_axis=None):
        positions = tuple(fb.position for fb in feedback)
        history = self.history
        if history and sampled_at - history[-1][0] > self.window_s:
            self.reset()
        if not history or sampled_at > history[-1][0]:
            history.append((sampled_at, positions))
        while history[0][0] < sampled_at - self.window_s:
            history.popleft()
        # 位移用未折返的原始角度求差，再与速度换到同一 DH 方向。
        origin = history[0][1]
        axes = self.settings.axes
        torques = [0.0] * len(feedback)
        indices = range(len(feedback)) if tuning_axis is None else (tuning_axis - 1,)
        for i in indices:
            ratio = Robot_UR.ratio[i]
            velocity = feedback[i].velocity / ratio
            travel = (positions[i] - origin[i]) / ratio
            axis = axes[i]
            motion = self.motion[i]
            weight = motion.startup_weight(positions[i] / ratio, travel, velocity, sampled_at, axis)
            torques[i], motion.stiction_gain = axis.torque_and_gain(velocity, weight, motion.start_reversed)
        self.joint_torques = tuple(torques)
        return np.asarray(self.joint_torques) / Robot_UR.ratio
