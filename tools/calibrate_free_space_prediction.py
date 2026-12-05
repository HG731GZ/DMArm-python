"""从一份六轴自由空间遥操作 CSV 辨识运动上限和等效滞后，更新主端配置。"""

import csv
from dataclasses import asdict, dataclass, replace
from itertools import groupby
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.optimize import minimize

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmarm.control.FreeSpacePredictor import PREDICTION_CONFIG_PATH, PredictionConfig, advance_joint


MOVING_SPEED_RAD_S = 0.05  # 排除静止噪声的从端速度幅值，单位 rad/s
PLATEAU_S = 0.12  # 辨识限速所需的最短连续高速段，单位 s
MAX_SAMPLE_GAP_S = 0.030  # 速度斜率辨识允许的最大相邻采样间隔，单位 s
TRANSITION_DURATION_S = (0.020, 0.35)  # 单次加减速中段可辨识的持续时间范围，单位 s
MAX_DELAY_MS = 1000  # 等效滞后搜索上限，单位 ms
COARSE_DELAY_MS = 25  # 滞后粗搜间距，局部细搜间距为 1 ms

JOINT_COLUMNS = [f"{side}_j{axis}_{field}" for side, field in
                 (("master", "q_rad"), ("slave", "q_rad"), ("slave", "dq_rad_s")) for axis in range(1, 7)]
SAMPLE_COLUMNS = ["elapsed_s", "time_unix_s", "slave_received_unix_s", "t4_us", "t_state_us", *JOINT_COLUMNS]


@dataclass
class Segment:
    grid: np.ndarray
    command: np.ndarray
    received: np.ndarray
    source_time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray


def following_session(row):
    if row["master_udp_mode"] == "1" and row["slave_teleop_state"] in ("1", "2") and row["t_state_us"] != "0":
        return row["slave_generation"], row["slave_teleop_state"], row["echo_master_session"]
    return None


def read_segments(path, step):
    """保留实发指令，每个连续跟随段在首个可配对的新回包处独立初始化。"""
    segments = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {*SAMPLE_COLUMNS, "master_udp_mode", "slave_teleop_state", "slave_generation", "echo_master_session"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"遥操作 CSV 缺少字段 {', '.join(sorted(missing))}")
        for session, rows in groupby(reader, following_session):
            if session is None:
                continue
            data = np.array([[float(row[name]) for name in SAMPLE_COLUMNS] for row in rows])
            if not np.isfinite(data).all():
                raise ValueError("跟随段的时间、实发角度和从端位置速度须为有限数值")
            sent, wall, received_wall, t4, source = data[:, :5].T
            # 本行记录紧跟发送。用主端墙钟的帧龄把接收 QPC 对齐到日志单调时间轴。
            rx = (t4 - t4[0]) * 1e-6
            rx += np.median(sent - (wall - received_wall) - rx)
            unique = np.r_[True, np.diff(t4) != 0] & (rx >= sent[0])
            received = rx[unique]
            if len(received) < 2:
                continue
            if (np.diff(sent) <= 0).any() or (np.diff(received) <= 0).any():
                raise ValueError("跟随段内的发布或接收时刻未按时间递增")
            origin = received[0]
            received -= origin
            grid = np.arange(int(np.ceil(received[-1] / step)) + 1) * step
            # 与在线模型一致，先在固定网格零阶保持实发角度，再施加逐轴滞后。
            indices = np.searchsorted(sent, origin + grid[:-1], side="right") - 1
            command = np.unwrap(data[:, 5:11], axis=0)[indices]
            segments.append(Segment(grid, command, received, source[unique] * 1e-6,
                                    data[unique, 11:17], data[unique, 17:23]))
    if not segments:
        raise ValueError("日志中没有主端发布且从端跟随的有效回包")
    return segments


def velocity_runs(segments):
    """回包可能复用同一份速度缓存，按从端采样时刻去重，在采样缺口处分段。"""
    runs = []
    for seg in segments:
        fresh = (seg.source_time > 0) & np.r_[True, np.diff(seg.source_time) != 0]
        time, velocity = seg.source_time[fresh], seg.velocity[fresh]
        for ids in np.split(np.arange(len(time)), np.flatnonzero(np.diff(time) > MAX_SAMPLE_GAP_S) + 1):
            if len(ids) >= 2:
                runs.append((time[ids], velocity[ids]))
    return runs


def crossing(time, velocity, left, level):
    fraction = (level - velocity[left]) / (velocity[left + 1] - velocity[left])
    return time[left] + fraction * (time[left + 1] - time[left])


def motion_samples(runs, axis):
    """从正反向持续平台和两侧 20%～80% 的速度斜率，取得四项运动上限的样本。"""
    speeds, starts, brakes = [], [], []
    min_duration, max_duration = TRANSITION_DURATION_S
    for sign, name in ((1, "正向"), (-1, "负向")):
        moving = np.concatenate([sign * v[:, axis] for _, v in runs])
        moving = moving[moving > MOVING_SPEED_RAD_S]
        if not len(moving):
            raise ValueError(f"J{axis + 1} 缺少{name}运动样本")
        low, high = np.percentile(moving, 90) * np.array([0.2, 0.8])
        plateaus, slopes = [], []
        for time, velocity in runs:
            v = sign * velocity[:, axis]
            # 一次越过低阈值的运动只取首次加速和末次制动，避免平台抖动重复计数。
            edges = np.flatnonzero(np.diff(np.r_[False, v > low, False]))
            for left, end in edges.reshape(-1, 2):
                top = np.flatnonzero(v[left:end] >= high) + left
                groups = np.split(top, np.flatnonzero(np.diff(top) > 1) + 1)
                sustained = [g for g in groups if len(g) and time[g[-1]] - time[g[0]] >= PLATEAU_S]
                if not sustained:
                    continue
                plateaus.append(np.median(v[np.concatenate(sustained)]))
                if left > 0:
                    duration = crossing(time, v, top[0] - 1, high) - crossing(time, v, left - 1, low)
                    if min_duration <= duration <= max_duration:
                        slopes.append((high - low) / duration)
                if end < len(v):
                    duration = crossing(time, v, end - 1, low) - crossing(time, v, top[-1], high)
                    if min_duration <= duration <= max_duration:
                        brakes.append((high - low) / duration)
        if not slopes:
            raise ValueError(f"J{axis + 1} 缺少{name}加速至持续平台的完整片段")
        speeds.extend(plateaus)
        starts.append(slopes)
    if not brakes:
        raise ValueError(f"J{axis + 1} 缺少从持续平台制动的完整片段")
    return speeds, *starts, brakes


def position_rmse(segments, axis, limits, delay, step):
    """在每个独立回包的主端接收时刻比较预测和实测最短角差，返回 rad。"""
    speed, positive, negative, braking = limits
    squared_error, count = 0., 0
    for seg in segments:
        ticks = seg.grid[:-1]
        targets = np.interp(ticks - delay, ticks, seg.command[:, axis])
        q, dq = float(seg.position[0, axis]), float(seg.velocity[0, axis])
        positions = [q]
        for target in targets.tolist():
            q, dq = advance_joint(q, dq, target, speed, positive, negative, braking, step)
            positions.append(q)
        predicted = np.interp(seg.received, seg.grid, positions)
        errors = np.pi - (np.pi - (seg.position[:, axis] - predicted)) % (2 * np.pi)
        squared_error += np.sum(errors ** 2)
        count += len(errors)
    return float(np.sqrt(squared_error / count))


def fit_axis(segments, runs, axis, step):
    """先用实测中值粗搜滞后，再在运动样本的 5%～95% 分位范围内联合拟合。"""
    samples = motion_samples(runs, axis)
    lower, center, upper = np.array([np.percentile(values, [5, 50, 95]) for values in samples]).T

    def score(values):
        speed, positive, negative, braking, delay = map(float, values)
        return position_rmse(segments, axis, (speed, positive, negative, braking), delay, step)

    coarse_grid = range(0, MAX_DELAY_MS + 1, COARSE_DELAY_MS)
    coarse = min(coarse_grid, key=lambda ms: score((*center, ms / 1000)))
    initial = np.r_[center, coarse / 1000]
    bounds = [*zip(lower, upper), (0., MAX_DELAY_MS / 1000)]
    result = minimize(score, initial, method="Powell", bounds=bounds, options={"xtol": 0.0005, "ftol": 0.0005})
    if not result.success:
        raise ValueError(f"J{axis + 1} 自由空间模型拟合未收敛：{result.message}")
    # 先固定写入配置的运动上限精度，再按整数毫秒核对滞后和最终误差。
    best_model = min((initial, result.x), key=score)
    limits = np.round(best_model[:4], 6).tolist()

    def delay_error(ms):
        return score((*limits, ms / 1000))

    middle = min((*coarse_grid, round(best_model[4] * 1000)), key=delay_error)
    left, right = max(0, middle - COARSE_DELAY_MS), min(MAX_DELAY_MS, middle + COARSE_DELAY_MS)
    best = min(range(left, right + 1), key=delay_error)
    if best == MAX_DELAY_MS:
        raise ValueError(f"J{axis + 1} 的最优滞后达到搜索上限 {MAX_DELAY_MS} ms")
    parameters = (*limits, best / 1000)
    return parameters, score(parameters)


def calibrate(path, config):
    previous = config.model_parameters()
    segments = read_segments(path, previous.step_s)
    runs = velocity_runs(segments)
    if not runs:
        raise ValueError("缺少连续的从端位置速度采样时刻 t_state_us")
    print(f"有效跟随段 {len(segments)}，用于回放的独立回包 {sum(len(s.received) for s in segments)}")
    print("轴   限速(rad/s)  正加速  负加速  制动(rad/s²)  滞后(ms)  原/新位置RMSE(°)", flush=True)
    fits = []
    for axis in range(6):
        parameters, error = fit_axis(segments, runs, axis, previous.step_s)
        old_limits = (previous.speed[axis], previous.accel_positive[axis],
                      previous.accel_negative[axis], previous.braking[axis])
        old_error = position_rmse(segments, axis, tuple(map(float, old_limits)), previous.delay[axis], previous.step_s)
        fits.append(parameters)
        speed, positive, negative, braking, delay = parameters
        print(f"J{axis + 1}   {speed:8.4f}    {positive:6.2f}  {negative:6.2f}    {braking:6.2f}"
              f"      {delay * 1000:4.0f}      {np.degrees(old_error):.3f} / {np.degrees(error):.3f}", flush=True)
    speed, positive, negative, braking, delay = np.array(fits).T.tolist()
    return replace(config, speed_limit_rad_s=speed, accel_positive_rad_s2=positive,
                   accel_negative_rad_s2=negative, braking_rad_s2=braking, delay_s=delay)


def save_config(config):
    """六轴均完成辨识后，在配置所在目录原子替换文件。"""
    config.model_parameters()
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=PREDICTION_CONFIG_PATH.parent,
                              prefix="free_space_prediction_", suffix=".tmp", delete=False)
    pending = Path(temp.name)
    try:
        with temp:
            json.dump(asdict(config), temp, ensure_ascii=False, allow_nan=False, indent=2)
            temp.write("\n")
        pending.replace(PREDICTION_CONFIG_PATH)
    finally:
        pending.unlink(missing_ok=True)


def main():
    path = Path(input("请输入六轴无接触遥操作 CSV 日志路径：").strip().strip('"').strip("'"))
    try:
        save_config(calibrate(path, PredictionConfig.load()))
    except (OSError, ValueError) as error:
        raise SystemExit(f"标定失败：{error}") from error
    print(f"已更新 {PREDICTION_CONFIG_PATH}，重新启动主程序后生效。")


if __name__ == "__main__":
    main()
