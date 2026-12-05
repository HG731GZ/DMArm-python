"""按 5 ms 节拍配对原始遥测与机器人最近采用的源目标。"""

import csv
import json
from pathlib import Path

import numpy as np


def _columns(path, fields):
    """读取指定数值列，保持文件内的记录顺序。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream))
        return np.loadtxt(stream, delimiter=",", usecols=[header.index(f) for f in fields], ndmin=2)


def _axes(*names):
    return [f"{name}_{axis}" for name in names for axis in range(1, 7)]


def read_source_segments(directory: Path, window_size: int):
    """返回实际观测时刻及 q、dq、源角度、原始源速度、电流力矩。"""
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if "log_layout" in meta:
        folder = directory / meta["log_layout"]["telemetry_directory"]
        path, prefix = folder / "robot_telemetry.csv", "raw_"
    else:
        path, prefix = directory / "standard.csv", ""
    telemetry = _columns(path, [prefix + name for name in
                                ["timestamp", *_axes("actual_q", "actual_qd", "actual_current_as_torque")]])
    observed = np.rint(telemetry[:, 0] * 1e6).astype(np.int64)
    refs = _columns(directory / "reference.csv", ["reference_seq", *_axes("q_source", "qd_source_raw")])
    adoption = _columns(directory / "adoption.csv", ["robot_timestamp_s", "reference_seq"])
    adopted_at = np.rint(adoption[:, 0] * 1e6).astype(np.int64)
    if any(np.any(np.diff(x) <= 0) for x in (observed, refs[:, 0], adopted_at)):
        raise ValueError(f"{directory.name} 的遥测时标、参考序号或采用时标不连续递增")
    ids = np.searchsorted(refs[:, 0], adoption[:, 1])
    if np.any(ids == len(refs)) or np.any(refs[ids, 0] != adoption[:, 1]):
        raise ValueError(f"{directory.name} 的采用记录缺少源目标")
    with (directory / "sample.csv").open(encoding="utf-8-sig", newline="") as stream:
        samples = [(int(r["cycle_seq"]), round(float(r["robot_timestamp_s"]) * 1e6))
                   for r in csv.DictReader(stream)
                   if r["phase"] == "RUNNING" and r["fault_code"] == "0" and r["final"] == "0"]
    cycles, snapshots = np.array(samples).T
    breaks = (np.diff(cycles) != 5) | (np.abs(np.diff(snapshots) - 10000) > 2000)
    segments = []
    for block in np.split(snapshots, np.flatnonzero(breaks) + 1):
        # 每个 5 ms 时刻只取当时已经到达该机器人时标的最近一帧，2 ms 原生周期交替产生 4/6 ms 间隔。
        grid = np.arange(block[0], block[-1] + 1, 5000)
        idx = np.searchsorted(observed, grid, side="right") - 1
        stamps = observed[idx]
        used = np.searchsorted(adopted_at, stamps, side="right") - 1
        valid = (idx >= 0) & (grid - stamps < 2000) & (used >= 0)
        slots = np.flatnonzero(valid)
        for section in np.split(slots, np.flatnonzero(np.diff(slots) != 1) + 1):
            if len(section) < window_size:
                continue
            raw = telemetry[idx[section]]
            frames = np.column_stack((raw[:, 1:13], refs[ids[used[section]], 1:], raw[:, 13:]))
            if not np.isfinite(frames).all():
                raise ValueError(f"{directory.name} 的源输入或实测量存在缺测")
            segments.append((stamps[section], frames))
    if not segments:
        raise ValueError(f"{directory.name} 没有足够长的 200 Hz 数据段")
    return segments
