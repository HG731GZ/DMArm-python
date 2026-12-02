"""按实际主端指令预测从端自由空间运动，输出与回包接收时刻配对的状态。"""

from bisect import bisect_right
from dataclasses import dataclass
import json
from math import isfinite, pi, sqrt

import numpy as np

from dmarm import PROJECT_DIR


PREDICTION_CONFIG_PATH = PROJECT_DIR / "config" / "free_space_prediction.json"


@dataclass
class PredictionConfig:
    """自由空间模型和位置补偿设置，六轴数组按 J1～J6 排列。"""

    enabled: bool
    position_weight: list[float]
    speed_limit_rad_s: list[float]
    accel_positive_rad_s2: list[float]
    accel_negative_rad_s2: list[float]
    braking_rad_s2: list[float]
    delay_s: list[float]
    step_s: float

    @classmethod
    def load(cls):
        with PREDICTION_CONFIG_PATH.open(encoding="utf-8") as stream:
            try:
                config = cls(**json.load(stream))
            except (TypeError, ValueError) as error:
                raise ValueError(f"自由空间预测配置 {PREDICTION_CONFIG_PATH.name} 无效：{error}") from error
        if type(config.enabled) is not bool:
            raise ValueError("自由空间预测开关 enabled 须为 true 或 false")
        return config

    def model_parameters(self):
        return FreeSpaceParameters(self.speed_limit_rad_s, self.accel_positive_rad_s2,
                                   self.accel_negative_rad_s2, self.braking_rad_s2, self.delay_s, self.step_s)


@dataclass
class FreeSpaceParameters:
    speed: tuple
    accel_positive: tuple
    accel_negative: tuple
    braking: tuple
    delay: tuple
    step_s: float

    def __post_init__(self):
        for name in ("speed", "accel_positive", "accel_negative", "braking", "delay"):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (6,) or not np.isfinite(values).all():
                raise ValueError(f"自由空间预测 {name} 须按 J1～J6 填写六个有限值")
            if (values < 0).any() or (name != "delay" and (values == 0).any()):
                raise ValueError("预测速度、加速和制动上限须为正数，滞后须为非负数")
            setattr(self, name, values)
        if not isfinite(self.step_s) or self.step_s <= 0:
            raise ValueError("预测积分步长须为正的有限秒数")


def advance_joint(position, velocity, target, speed, accel_positive, accel_negative, braking, step):
    """在线预测与离线辨识共用的单轴积分，角度取最短差，反向先制动到零。"""
    error = pi - (pi - (target - position)) % (2 * pi)
    goal = (1. if error >= 0 else -1.) * min(speed, sqrt(2 * braking * abs(error)))
    change = goal - velocity
    speeding = velocity * change >= 0
    rate = (accel_positive if goal >= 0 else accel_negative) if speeding else braking
    next_velocity = velocity + max(-rate * step, min(rate * step, change))
    if velocity * next_velocity < 0 and not speeding:
        next_velocity = 0.
    return position + .5 * (velocity + next_velocity) * step, next_velocity


class FreeSpacePredictor:
    def __init__(self, parameters):
        self.parameters = parameters
        p = parameters
        # 六轴小向量使用 Python 标量推进，避免长回包间隔后集中分配大量 NumPy 临时数组。
        self.limits = tuple(zip(p.speed.tolist(), p.accel_positive.tolist(), p.accel_negative.tolist(),
                               p.braking.tolist(), (p.delay / p.step_s).tolist()))
        self.reset()

    def reset(self):
        """由连接、发布或跟随会话结束触发；力反馈按钮不重置模型。"""
        self.origin = None
        self.tick = 0
        self.q = self.dq = self.previous_q = self.previous_dq = None

    def initialize(self, received_at, q, dq):
        """每个会话仅用一次实测状态确定初值，后续完全由指令推进。"""
        self.origin = received_at
        self.tick = 0
        self.q = list(map(float, q))
        self.dq = list(map(float, dq))
        self.previous_q = self.q.copy()
        self.previous_dq = self.dq.copy()

    def advance(self, received_at, commands):
        """命令按单调发送时刻升序排列，覆盖上一回包至本次回包所需的延迟历史。"""
        step = self.parameters.step_s
        times = [command.sent_at for command in commands]
        elapsed = received_at - self.origin
        while self.tick * step < elapsed:
            # 与离线模型一致：先在固定积分网格上零阶保持实际指令，再取各轴滞后值。
            self.previous_q, self.previous_dq = self.q, self.dq
            q, dq = [], []
            for axis, (speed, accel_positive, accel_negative, braking, delay_steps) in enumerate(self.limits):
                past = max(0., self.tick - delay_steps)
                left = int(past)
                fraction = past - left
                lo = max(0, bisect_right(times, self.origin + left * step) - 1)
                hi = max(0, bisect_right(times, self.origin + min(left + 1, self.tick) * step) - 1)
                q0, q1 = float(commands[lo].q[axis]), float(commands[hi].q[axis])
                target = q0 + fraction * (pi - (pi - (q1 - q0)) % (2 * pi))
                next_q, next_dq = advance_joint(self.q[axis], self.dq[axis], target, speed,
                                                accel_positive, accel_negative, braking, step)
                q.append(next_q)
                dq.append(next_dq)
            self.q, self.dq = q, dq
            self.tick += 1
        if self.tick == 0:
            return np.array(self.q), np.array(self.dq)
        fraction = (elapsed - (self.tick - 1) * step) / step
        return (np.array([a + fraction * (b - a) for a, b in zip(self.previous_q, self.q)]),
                np.array([a + fraction * (b - a) for a, b in zip(self.previous_dq, self.dq)]))
