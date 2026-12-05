"""预测无负载剩余力矩，结合逐帧重力矩还原理论电机力矩并估计外力矩。"""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import AXES, MOTION_FIELDS
from .gravity import GRAVITY_PARAMETERS, gravity_torque


MOTION_DIM = len(MOTION_FIELDS) * AXES
FRAME_DIM = MOTION_DIM + AXES
TRAINING_TARGET = "actual_current_as_torque_minus_gravity"


class FreeSpaceTorqueNet(nn.Module):
    """从运动状态和历史剩余力矩变化预测无负载剩余力矩，单位 N·m。"""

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
        # 第 k 步只看扣重力后的 r[k-1] − r[k-2]。窗首两步的差分置零。
        past_residuals = frames[:, :-1, MOTION_DIM:]
        changes = torch.diff(past_residuals, dim=1) / self.scale[MOTION_DIM:]
        delayed_changes = F.pad(changes, (0, 0, 2, 0))
        _, hidden = self.gru(torch.cat((motion, delayed_changes), dim=-1))
        normalized = self.head(torch.cat((hidden[-1], motion[:, -1]), dim=-1))
        return normalized * self.scale[MOTION_DIM:] + self.center[MOTION_DIM:]


class TorqueEstimator:
    """输入电流换算力矩，返回无负载理论电机力矩以及实测减理论的残差，单位 N·m。"""

    def __init__(self, checkpoint: str | Path):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved.get("training_target") != TRAINING_TARGET
                or saved.get("gravity_parameters") != GRAVITY_PARAMETERS):
            raise ValueError("权重的训练目标或 UR5e 与夹钳重力参数与当前推理脚本不符，请使用同配置的残差模型")
        self.rate_hz = saved["rate_hz"]
        self.window_size = saved["window_size"]
        self.reference_fields = saved.get("reference_fields", ("q_ref", "qd_ref"))
        self.model = FreeSpaceTorqueNet(saved["hidden_size"])
        self.model.load_state_dict(saved["model"])
        self.model.eval()
        self.history = deque(maxlen=self.window_size)

    def reset(self):
        """开始新轨迹或采样中断时清空历史。"""
        self.history.clear()

    @torch.inference_mode()
    def update(self, q, dq, qd, dqd, tau, *, predict=True) -> tuple[np.ndarray, np.ndarray] | None:
        """每拍按权重的 reference_fields 输入目标。predict=False 只更新历史，第二项取反为环境侧力矩。"""
        frame = np.asarray((q, dq, qd, dqd, tau), dtype=np.float64)
        if frame.shape != (5, AXES):
            raise ValueError("每帧需按 q、dq、qd、dqd、τ 传入五组六轴值")
        gravity = gravity_torque(frame[0])
        frame[-1] -= gravity
        self.history.append(frame.reshape(FRAME_DIM).astype(np.float32))
        if not predict or len(self.history) < self.window_size:
            return None
        window = torch.from_numpy(np.stack(self.history)).unsqueeze(0)
        free_residual = self.model(window)[0].numpy()
        return gravity + free_residual, frame[-1] - free_residual
