"""六轴 UME 摩擦补偿、近零速运动判向和逐轴参数保存。"""

from collections import deque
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
    velocity_gain_nm_s_per_rad: float
    velocity_limit_nm: float

    def validate(self, node):
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError(f"J{node} 摩擦参数须为非负有限数")
        _, speed_limit, torque_limit = LIMITS[MOTOR_MODELS[node - 1]]
        if not self.min_speed_rad_s < self.max_speed_rad_s <= speed_limit:
            raise ValueError(f"J{node} 速度窗口须满足 0 ≤ 下限 < 上限 ≤ {speed_limit:g} rad/s")
        if max(self.stiction_nm, self.velocity_limit_nm) > torque_limit:
            raise ValueError(f"J{node} 单项补偿不得超过电机量程 {torque_limit:g} N·m")

    def torque(self, velocity, travel, min_travel):
        """关节侧随速项单独限幅。低速项需同向位移确认，在窗口两端连续过渡。"""
        proportional = self.velocity_gain_nm_s_per_rad * velocity
        viscous = max(-self.velocity_limit_nm, min(self.velocity_limit_nm, proportional))
        speed = abs(velocity)
        if (self.stiction_nm == 0 or not self.min_speed_rad_s < speed < self.max_speed_rad_s
                or abs(travel) < min_travel or travel * velocity <= 0):
            return viscous
        edge = 0.1 * (self.max_speed_rad_s - self.min_speed_rad_s)
        x = min(1.0, (speed - self.min_speed_rad_s) / edge, (self.max_speed_rad_s - speed) / edge)
        weight = x * x * (3 - 2 * x)
        return viscous + copysign(self.stiction_nm * weight, velocity)


class FrictionSettings:
    """界面单线程写入；控制线程每拍读取同一份不可变六轴参数。"""

    def __init__(self, path):
        self.path = Path(path)
        self.enabled = False  # 每次启动由操作者在主窗口启用，不写入逐轴参数文件。
        self.tuning_enabled = True  # 总开关启用后，允许在调参窗口单独切换当前轴的助力。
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


class FrictionCompensation:
    def __init__(self, settings, direction_window_s, min_travel_rad):
        if not all(isfinite(v) and v > 0 for v in (direction_window_s, min_travel_rad)):
            raise ValueError("摩擦判向的时间窗和最小位移须为正的有限值")
        self.settings = settings
        self.window_s = direction_window_s
        self.min_travel = min_travel_rad
        self.history = deque()
        self.reset()

    def reset(self):
        self.history.clear()
        self.joint_torques = (0.0,) * 6

    def motor_torques(self, feedback, sampled_at):
        positions = tuple(fb.position for fb in feedback)
        history = self.history
        if not history or sampled_at > history[-1][0]:
            history.append((sampled_at, positions))
        while history[0][0] < sampled_at - self.window_s:
            history.popleft()
        # 位移用未折返的原始角度求差，再与速度换到同一 DH 方向。
        origin = history[0][1]
        self.joint_torques = tuple(
            axis.torque(fb.velocity / ratio, (fb.position - start) / ratio, self.min_travel)
            for axis, fb, start, ratio in zip(self.settings.axes, feedback, origin, Robot_UR.ratio)
        )
        return np.asarray(self.joint_torques) / Robot_UR.ratio
