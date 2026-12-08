"""按从端采用的原始目标记录每轴跟踪偏差和空载模型的切换权重。"""

from typing import NamedTuple

import numpy as np

from .Robot_UR import Robot_UR


def six_values(name, values):
    result = np.asarray(values, dtype=float)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f"{name} 须按 J1～J6 填写六个有限值")
    return result


class SourceTracking(NamedTuple):
    error: tuple
    error_rate: tuple
    weight: tuple


class TrackingWindow:
    def __init__(self, start, full, size):
        self.start = six_values("角差过渡下界", start)
        self.span = six_values("角差过渡上界", full) - self.start
        if size < 2 or (self.start < 0).any() or (self.span <= 0).any():
            raise ValueError("角差窗口至少两帧，逐轴过渡上界须大于下界且下界非负")
        self.history = np.zeros((size, 6))
        self.weight = np.zeros(6)
        self.release_step = 1 / (size - 1)
        self.segment = None
        self.index = 0

    def update(self, frame):
        """每个实际收到的有效业务包推进一次，推理重用同一包时不重复推进。"""
        if frame.torque_segment != self.segment:
            self.history.fill(0)
            self.weight.fill(0)
            self.index = 0
            self.segment = frame.torque_segment
        error = Robot_UR.wrap(np.subtract(frame.q_source, frame.q))
        rate = np.subtract(frame.dq_source, frame.dq)
        x = np.clip((abs(error) - self.start) / self.span, 0, 1)
        self.history[self.index] = x * x * (3 - 2 * x)
        self.index = (self.index + 1) % len(self.history)
        self.weight = np.maximum(self.history.max(axis=0), self.weight - self.release_step)
        return SourceTracking(tuple(error), tuple(rate), tuple(self.weight))


class ReplayObservation(NamedTuple):
    tick_us: int
    fb_seq: int
    tracking: SourceTracking
    replay: tuple
    spring_damping: tuple
    release_gain: tuple
    torque: tuple
