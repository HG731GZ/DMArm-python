"""回放主端可见的 UDP，按同一机器人观测将估计外力矩与 UR 末端载荷投影配对。"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from JointTorqueIdentification import atomic_output
from JointTorqueIdentification.gravity import UR5E_LINKS, gravity_torque
from JointTorqueIdentification.model import TorqueEstimator
from JointTorqueIdentification.source_data import _axes, _columns
from JointTorqueIdentification.udp_data import read_udp_segments


def jacobian(q):
    """按标准 DH 计算基座系表达、作用点为法兰中心的几何雅可比。"""
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    axes, origins = [], []
    for j, (a, d, alpha, _, _) in enumerate(UR5E_LINKS):
        origins.append(transform[:, :3, 3])
        axes.append(transform[:, :3, 2])
        c, s = np.cos(q[:, j]), np.sin(q[:, j])
        ca, sa = np.cos(alpha), np.sin(alpha)
        step = np.zeros_like(transform)
        step[:, 0, :] = np.stack((c, -s * ca, s * sa, a * c), axis=-1)
        step[:, 1, :] = np.stack((s, c * ca, -c * sa, a * s), axis=-1)
        step[:, 2, :] = (0, sa, ca, d)
        step[:, 3, 3] = 1
        transform = transform @ step
    z = np.stack(axes, axis=1)
    linear = np.cross(z, transform[:, None, :3, 3] - np.stack(origins, axis=1))
    return np.concatenate((linear, z), axis=2).transpose(0, 2, 1)


def observation_keys(rows):
    """同一 RTDE 帧的 18 个双精度数在此批报文及原始遥测中逐值相同。"""
    rows = np.ascontiguousarray(rows)
    return rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1]))).ravel()


def match_wrench(directory, frames):
    meta = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    if meta["tcp_offset"] != [0] * 6:
        raise ValueError("此回放的关节投影要求 TCP 位于法兰原点")
    path = directory / meta["log_layout"]["telemetry_directory"] / "robot_telemetry.csv"
    telemetry = _columns(path, ["raw_timestamp", *_axes("raw_actual_q", "raw_actual_qd",
                         "raw_actual_current_as_torque", "raw_actual_TCP_force")])
    keys = observation_keys(telemetry[:, 1:19])
    query = observation_keys(np.column_stack((frames[:, :12], frames[:, -6:])))
    order = np.argsort(keys)
    sorted_keys = keys[order]
    left = np.searchsorted(sorted_keys, query)
    right = np.searchsorted(sorted_keys, query, side="right")
    if not np.all(right - left == 1):
        raise ValueError(f"有 {np.count_nonzero(right - left != 1)} 拍无法唯一配对原始观测")
    matches = telemetry[order[left]]
    return matches[:, 0], matches[:, -6:]


@torch.inference_mode()
def predict_motor(estimator, frames):
    """对一个连续段按训练时的窗口布局批量计算空载电机力矩。"""
    size = estimator.window_size
    offset = gravity_torque(frames[:, :6])
    residual_frames = frames.copy()
    residual_frames[:, -6:] -= offset
    windows = torch.from_numpy(residual_frames.astype(np.float32)).unfold(0, size, 1).transpose(1, 2)
    residual = torch.cat([estimator.model(windows[i:i+256]) for i in range(0, len(windows), 256)]).numpy()
    return offset[size-1:] + residual


def evaluate(directory, checkpoint, output):
    estimator = TorqueEstimator(checkpoint)
    if estimator.reference_fields != ("q_source", "qd_source") or estimator.rate_hz != 200:
        raise ValueError("请选择使用 UDP 源目标训练的 200 Hz 权重")
    torch.set_num_threads(1)
    size = estimator.window_size
    ticks, samples, free = [], [], []
    segments = read_udp_segments(directory, size)
    for stamps, frames in segments:
        ticks.append(stamps[size-1:])
        samples.append(frames[size-1:])
        free.append(predict_motor(estimator, frames))

    frames = np.concatenate(samples)
    free = np.concatenate(free)
    current = frames[:, -6:]
    estimate = free - current
    robot_time, wrench = match_wrench(directory, frames)
    reference = np.einsum("nij,ni->nj", jacobian(frames[:, :6]), wrench)
    with atomic_output(output, "x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["slave_monotonic_us", "robot_timestamp_s",
                         *_axes("tau_raw_nm", "tau_free_nm", "tau_environment_nm", "ur_equivalent_nm"),
                         "Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"])
        writer.writerows(np.column_stack((np.concatenate(ticks), robot_time, current, free,
                                          estimate, reference, wrench)))
    print(f"{directory.name}：{len(segments)} 段，{len(estimate)} 个有效窗口，"
          f"对应 {len(np.unique(robot_time))} 个不同的机器人观测。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parent
                        / "checkpoints" / "gravity_residual_udp_200hz.pt")
    args = parser.parse_args()
    evaluate(args.run, args.checkpoint, args.output)
