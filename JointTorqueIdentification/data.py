"""从阻抗轨迹快照和独立的补偿力矩测量中提取连续的六轴时间窗。"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from . import AXES, MOTION_FIELDS

MOTION_COLUMNS = tuple(
    f"{field}_{joint}" for field in MOTION_FIELDS for joint in range(1, AXES + 1)
)
TORQUE_COLUMNS = tuple(f"values_nm_{joint}" for joint in range(1, AXES + 1))
SNAPSHOT_HZ = 100  # 正常阶段每五个 2 ms 控制周期记录一次快照
MAX_TORQUE_AGE_US = 4_000  # 允许回看的最大力矩观测间隔，单位 μs
CLOCK_TOLERANCE_US = 2_000  # 快照时标允许一个 RTDE 周期的偏差，单位 μs


def read_run(directory: Path, rate_hz: int, window_size: int) -> list[torch.Tensor]:
    """按同一轮机器人观测时间做向后匹配，返回可独立开窗的连续片段。"""
    with (directory / "metadata.json").open(encoding="utf-8") as stream:
        meta = json.load(stream)
    run_id = meta["run_id"]
    telemetry = directory / meta["log_layout"]["telemetry_directory"]

    snapshot_us, cycles, motion = [], [], []
    with (directory / "sample.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["phase"] != "RUNNING" or row["fault_code"] != "0" or row["final"] != "0":
                continue
            if int(row["run_id"]) != run_id:
                raise ValueError(f"{directory.name} 的快照与控制轮次不符")
            snapshot_us.append(round(float(row["robot_timestamp_s"]) * 1_000_000))
            cycles.append(int(row["cycle_seq"]))
            motion.append([float(row[col]) for col in MOTION_COLUMNS])

    torque_us, torques = [], []
    previous_seq = -1
    with (telemetry / "compensated_joint_torque.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            seq = int(row["sample_seq"])
            if int(row["run_id"]) != run_id or seq <= previous_seq:
                raise ValueError(f"{directory.name} 的补偿力矩轮次或采样号不符")
            previous_seq = seq
            torque_us.append(round(float(row["robot_timestamp_s"]) * 1_000_000))
            torques.append([float(row[col]) for col in TORQUE_COLUMNS])

    if not snapshot_us or not torque_us:
        raise ValueError(f"{directory.name} 缺少正常运行快照或补偿力矩")
    times = np.asarray(snapshot_us, dtype=np.int64)
    measured_at = np.asarray(torque_us, dtype=np.int64)
    if np.any(np.diff(times) <= 0) or np.any(np.diff(measured_at) <= 0):
        raise ValueError(f"{directory.name} 的机器人观测时间未严格递增")

    # 每个状态时刻只使用已经观测到的力矩。负索引表示尚无可用测量。
    latest = np.searchsorted(measured_at, times, side="right") - 1
    age_us = times - measured_at[np.maximum(latest, 0)]
    valid = (latest >= 0) & (age_us <= MAX_TORQUE_AGE_US)
    aligned = np.column_stack((np.asarray(motion, dtype=np.float32)[valid],
                               np.asarray(torques, dtype=np.float32)[latest[valid]]))
    if not np.isfinite(aligned).all():
        raise ValueError(f"{directory.name} 的有效观测中含有非有限值")

    # 先在原始 100 Hz 轴上切断日志缺口，再在各片段内独立抽取 50 或 100 Hz。
    elapsed = np.diff(times[valid])
    discontinuity = ((np.diff(np.asarray(cycles)[valid]) != 5)
                     | (np.abs(elapsed - 1_000_000 // SNAPSHOT_HZ) > CLOCK_TOLERANCE_US))
    blocks = np.split(aligned, np.flatnonzero(discontinuity) + 1)
    stride = SNAPSHOT_HZ // rate_hz
    segments = []
    for block in blocks:
        sampled = block[::stride]
        if len(sampled) >= window_size:
            segments.append(torch.from_numpy(np.ascontiguousarray(sampled)))
    if not segments:
        raise ValueError(f"{directory.name} 没有足以组成 {window_size} 帧时间窗的连续片段")
    return segments


def window_dataset(segments: list[torch.Tensor], window_size: int) -> ConcatDataset:
    """每个窗口形状为（时间步，30），重叠窗口共享片段存储。"""
    return ConcatDataset([frames.unfold(0, window_size, 1).transpose(1, 2) for frames in segments])
