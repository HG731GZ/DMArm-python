"""按主端 5 ms 推理节拍回放从端实际发送的反馈包。"""

import csv
import json
from pathlib import Path

import numpy as np

from .source_data import _axes, _columns


PERIOD_US = 5000
MAX_STATE_AGE_US = 20000  # 四拍未取得新状态即中断历史，单位 μs


def read_udp_segments(directory: Path, window_size: int):
    """返回从端单调时间网格和主端在各拍可见的五组六轴量。"""
    with (directory / "events.csv").open(encoding="utf-8-sig", newline="") as stream:
        transitions = [(round(float(r["record_host_monotonic_s"]) * 1e6), json.loads(r["payload_json"]))
                       for r in csv.DictReader(stream) if r["kind"] == "state_transition"]
    start = next(t for t, event in transitions if event["current"] == "RUNNING")
    end = next(t for t, event in transitions if event["previous"] == "RUNNING")
    data = _columns(directory / "udp_feedback.csv", [
        "send_done_us", "success", "kind", "fb_seq", "t_state_us", "t_control_us",
        *_axes("q_actual", "qd_actual", "q_source", "qd_source", "tau_raw"),
    ])
    sent, success, kind, seq, state, control = data[:, :6].T
    valid = ((sent >= start) & (sent < end) & (success == 1) & (kind == 0)
             & (state >= start) & (control >= start) & np.isfinite(data[:, 6:]).all(axis=1))
    rows = np.flatnonzero(valid)
    # 序号间断或无效包后重新建窗。每个时刻只用该拍之前已经完成发送的包。
    segments = []
    grid = np.arange(start, end, PERIOD_US)
    for block in np.split(rows, np.flatnonzero((np.diff(rows) != 1) | (np.diff(seq[rows]) != 1)) + 1):
        if not len(block):
            continue
        ticks = grid[(grid >= sent[block[0]]) & (grid <= sent[block[-1]])]
        idx = block[np.searchsorted(sent[block], ticks, side="right") - 1]
        fresh = np.flatnonzero(ticks - state[idx] <= MAX_STATE_AGE_US)
        for section in np.split(fresh, np.flatnonzero(np.diff(fresh) != 1) + 1):
            if len(section) >= window_size:
                segments.append((ticks[section], data[idx[section], 6:]))
    if not segments:
        raise ValueError(f"{directory.name} 没有足够长的有效 UDP 反馈段")
    return segments
