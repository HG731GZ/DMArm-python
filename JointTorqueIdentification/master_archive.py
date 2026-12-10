"""按主端已记录的收包时刻回放空载性能日志，在指定时间切分训练与留出段。"""

import csv
from pathlib import Path

import numpy as np

from . import MAX_STATE_AGE_US, PERIOD_US


def read_master_archive(path: Path, train_end_s: float, window_size: int):
    fields = [f"slave_j{axis}_{quantity}" for quantity in
              ("q_rad", "dq_rad_s", "q_source_rad", "dq_source_rad_s", "raw_torque_nm")
              for axis in range(1, 7)]
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        timing, frames = [], []
        previous = None
        for row in rows:
            identity = (row["slave_session"], row["fb_seq"])
            if identity == previous:
                continue
            previous = identity
            timing.append((float(row["elapsed_s"]), int(row["t4_us"]),
                           int(row["t3_us"]) - int(row["t_state_us"]),
                           int(row["slave_teleop_state"]), int(row["source_cmd_seq"])))
            frames.append([float(row[c]) for c in fields])
    elapsed, received, age, state, source = np.asarray(timing).T
    received = received.astype(np.int64)
    frames = np.asarray(frames)
    if np.any(np.diff(received) <= 0) or not 0 < train_end_s < elapsed[-1]:
        raise ValueError("收包时刻应严格递增，训练截止时刻须在本轮日志内")
    splits = []
    # 两部分各自从首包重新建窗。缺失 UDP 快照时保持最近已记录整包，超过帧龄上限即切断。
    for side in (elapsed < train_end_s, elapsed >= train_end_s):
        indices = np.flatnonzero(side)
        grid = np.arange(received[indices[0]], received[indices[-1]] + 1, PERIOD_US)
        chosen = np.searchsorted(received, grid, side="right") - 1
        valid = ((grid - received[chosen] + age[chosen] <= MAX_STATE_AGE_US)
                 & (state[chosen] == 2) & (source[chosen] > 0) & np.isfinite(frames[chosen]).all(axis=1))
        slots = np.flatnonzero(valid)
        splits.append([(grid[block], frames[chosen[block]]) for block in
                       np.split(slots, np.flatnonzero(np.diff(slots) != 1) + 1) if len(block) >= window_size])
    if not all(splits):
        raise ValueError("训练和留出部分均需包含完整的有效窗口")
    return splits
