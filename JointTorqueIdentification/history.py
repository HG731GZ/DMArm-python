"""训练权重回放与主端部署共用的逐拍扣重力预处理和历史窗口。"""

from collections import deque
from typing import NamedTuple

import numpy as np

from . import AXES
from .gravity import gravity_torque


class TorqueInput(NamedTuple):
    features: np.ndarray
    gravity: np.ndarray
    motor_residual: np.ndarray


def prepare_input(q, dq, qd, dqd, tau) -> TorqueInput:
    """按一条反馈计算重力和电机侧残差，保留网络所需的单精度特征。"""
    frame = np.asarray((q, dq, qd, dqd, tau), dtype=np.float64)
    if frame.shape != (5, AXES):
        raise ValueError("每帧需按 q、dq、qd、dqd、τ 传入五组六轴值")
    gravity = gravity_torque(frame[0])
    frame[-1] -= gravity
    return TorqueInput(frame.reshape(-1).astype(np.float32), gravity, frame[-1])


class TorqueHistory:
    def __init__(self, window_size):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def reset(self):
        """新轨迹或节拍中断后重新建窗。"""
        self.history.clear()

    def update(self, q, dq, qd, dqd, tau, *, predict=True):
        """返回空载电机力矩和电机侧残差，单位 N·m。"""
        return self.append_input(prepare_input(q, dq, qd, dqd, tau), predict=predict)

    def append_input(self, sample: TorqueInput, *, predict):
        """一个 5 ms 网格点入窗一次，相邻网格点可采用同一条已处理反馈。"""
        self.history.append(sample.features)
        if not predict or len(self.history) < self.window_size:
            return None
        free_residual = self.predict_residual(np.stack(self.history)[None])
        return sample.gravity + free_residual, sample.motor_residual - free_residual
