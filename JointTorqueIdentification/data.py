"""对齐从端快照与电流换算力矩，按连续的实际运动轨迹组成训练窗口。"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset

from . import AXES, MOTION_FIELDS
from .gravity import gravity_torque
from .source_data import read_source_segments
from .udp_data import read_udp_segments

MOTION_COLUMNS = tuple(
    f"{field}_{joint}" for field in MOTION_FIELDS for joint in range(1, AXES + 1)
)
SNAPSHOT_HZ = 100  # 正常阶段每五个 2 ms 控制周期记录一次快照
CLOCK_TOLERANCE_US = 2_000  # 快照时标允许一个 RTDE 周期的偏差，单位 μs


def _match_motor_torque(directory: Path, meta: dict, snapshot_us: list[int]):
    """在同一机器人时刻取六轴电流力矩，两种日志布局使用同一 RTDE 信号。"""
    if "log_layout" in meta:
        telemetry = directory / meta["log_layout"]["telemetry_directory"]
        path = telemetry / "robot_telemetry.csv"
        time_field, prefix = "raw_timestamp", "raw_"
        with (telemetry / "metadata.json").open(encoding="utf-8") as stream:
            telemetry_id = json.load(stream)["run_id"]
    else:
        path = directory / "standard.csv"
        time_field, prefix = "timestamp", ""
        telemetry_id = None

    by_time = {stamp: i for i, stamp in enumerate(snapshot_us)}
    matched = np.zeros(len(snapshot_us), dtype=bool)
    motor = np.empty((len(snapshot_us), AXES), dtype=np.float64)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        time_col = header.index(time_field)
        torque_cols = [header.index(f"{prefix}actual_current_as_torque_{j}") for j in range(1, AXES + 1)]
        run_col = header.index("record_run_id") if telemetry_id is not None else None
        for row in rows:
            index = by_time.get(round(float(row[time_col]) * 1_000_000))
            if index is None:
                continue
            if matched[index] or (run_col is not None and row[run_col] != telemetry_id):
                raise ValueError(f"{path} 的电流力矩时刻重复或遥测轮次不符")
            motor[index] = [float(row[col]) for col in torque_cols]
            matched[index] = True
    return matched, motor


def read_motor_segments(directory: Path, rate_hz: int, window_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """返回连续片段，每段包含机器人时间（μs）以及 q、dq、qd、dqd、原始电机力矩。"""
    if rate_hz == 200:
        return read_source_segments(directory, window_size)
    with (directory / "metadata.json").open(encoding="utf-8") as stream:
        meta = json.load(stream)
    run_id = meta["run_id"]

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

    if not snapshot_us:
        raise ValueError(f"{directory.name} 缺少正常运行快照")
    times = np.asarray(snapshot_us, dtype=np.int64)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{directory.name} 的机器人观测时间未严格递增")
    valid, motor = _match_motor_torque(directory, meta, snapshot_us)
    times = times[valid]
    aligned = np.column_stack((np.asarray(motion)[valid], motor[valid]))
    if not np.isfinite(aligned).all():
        raise ValueError(f"{directory.name} 的有效观测中含有非有限值")

    # 先在原始 100 Hz 轴上切断日志缺口，再在各片段内独立抽取 50 或 100 Hz。
    elapsed = np.diff(times)
    discontinuity = ((np.diff(np.asarray(cycles)[valid]) != 5)
                     | (np.abs(elapsed - 1_000_000 // SNAPSHOT_HZ) > CLOCK_TOLERANCE_US))
    blocks = np.split(np.arange(len(times)), np.flatnonzero(discontinuity) + 1)
    stride = SNAPSHOT_HZ // rate_hz
    segments = []
    for block in blocks:
        sampled = block[::stride]
        if len(sampled) >= window_size:
            segments.append((times[sampled], aligned[sampled]))
    if not segments:
        raise ValueError(f"{directory.name} 没有足以组成 {window_size} 帧时间窗的连续片段")
    return segments


def read_run(directory: Path, rate_hz: int, window_size: int, udp=False) -> list[torch.Tensor]:
    """第五组量同时用作因果历史的来源和训练标签，单位为扣除总重力后的 N·m。"""
    segments = []
    raw = read_udp_segments(directory, window_size) if udp else read_motor_segments(directory, rate_hz, window_size)
    for _, frames in raw:
        frames[:, -AXES:] -= gravity_torque(frames[:, :AXES])
        segments.append(torch.from_numpy(frames.astype(np.float32)))
    return segments


def window_dataset(segments: list[torch.Tensor], window_size: int) -> ConcatDataset:
    """每个窗口形状为（时间步，30），重叠窗口共享片段存储。"""
    return ConcatDataset([frames.unfold(0, window_size, 1).transpose(1, 2) for frames in segments])
