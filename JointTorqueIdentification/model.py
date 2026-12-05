"""从当前运动状态与历史观测预测无负载补偿力矩，并计算六轴外力矩残差。"""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import AXES, MOTION_FIELDS


MOTION_DIM = len(MOTION_FIELDS) * AXES
FRAME_DIM = MOTION_DIM + AXES


class FreeSpaceTorqueNet(nn.Module):
    """单向 GRU 学习换向和关节耦合，输出与 UR 补偿测量同口径的 N·m。"""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.register_buffer("center", torch.zeros(FRAME_DIM))
        self.register_buffer("scale", torch.ones(FRAME_DIM))
        self.gru = nn.GRU(FRAME_DIM, hidden_size, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden_size + MOTION_DIM, 32), nn.SiLU(), nn.Linear(32, AXES))

    def fit_scaling(self, training_segments: list[torch.Tensor]):
        """仅用训练轮次的原始帧估计尺度，每帧计一次。"""
        scale, center = torch.std_mean(torch.cat(training_segments).double(), dim=0, correction=0)
        self.center.copy_(center)
        self.scale.copy_(torch.where(scale > 1e-6, scale, 1.0))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        motion = (frames[:, :, :MOTION_DIM] - self.center[:MOTION_DIM]) / self.scale[:MOTION_DIM]
        # 第 k 步只看 τ[k-1] − τ[k-2]。窗首两步的差分置零。
        past_torque = frames[:, :-1, MOTION_DIM:]
        changes = torch.diff(past_torque, dim=1) / self.scale[MOTION_DIM:]
        delayed_changes = F.pad(changes, (0, 0, 2, 0))
        _, hidden = self.gru(torch.cat((motion, delayed_changes), dim=-1))
        normalized = self.head(torch.cat((hidden[-1], motion[:, -1]), dim=-1))
        return normalized * self.scale[MOTION_DIM:] + self.center[MOTION_DIM:]


class TorqueEstimator:
    """按训练频率接收五种六轴量，历史攒满后返回无负载力矩、外力矩，单位 N·m。"""

    def __init__(self, checkpoint: str | Path):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.rate_hz = saved["rate_hz"]
        self.window_size = saved["window_size"]
        self.model = FreeSpaceTorqueNet(saved["hidden_size"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.history = deque(maxlen=self.window_size)

    def reset(self):
        """开始新轨迹或采样中断时清空历史。"""
        self.history.clear()

    @torch.inference_mode()
    def update(self, q, dq, qd, dqd, tau) -> tuple[np.ndarray, np.ndarray] | None:
        frame = np.asarray((q, dq, qd, dqd, tau), dtype=np.float32)
        if frame.shape != (5, AXES):
            raise ValueError("每帧需按 q、dq、qd、dqd、τ 传入五组六轴值")
        self.history.append(frame.reshape(FRAME_DIM))
        if len(self.history) < self.window_size:
            return None
        window = torch.from_numpy(np.stack(self.history)).unsqueeze(0)
        theoretical = self.model(window)[0].numpy()
        return theoretical, frame[-1] - theoretical
