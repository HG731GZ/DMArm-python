"""在 dmarm 环境直接运行。先支撑好主臂并释放 CAN FD 通道，再采集六轴 MIT 空指令反馈。"""

import csv
import json
from contextlib import ExitStack
from datetime import datetime
from math import inf
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmarm import PROJECT_DIR
from dmarm.canfd.CanProcess import CAPTURED_FEEDBACK
from dmarm.canfd.CanWorker import JOINTS
from dmarm.canfd.DMMotor import (
    JOINT_VELOCITY_ZERO_CODE, MODE_NAMES, VELOCITY_CALIBRATION_FRAME, MotorVelocityCorrection, Read,
)
from dmarm.canfd.USBCANFD import uninterrupted
from dmarm.canfd.zlgcan import ZlgError
from dmarm.control.Robot_UR import Robot_UR
from main import CANFD_USE_TX_QUEUE, VELOCITY_CALIBRATION_PATH, create_can_bus


# CAN FD 设备、发送队列、轮间隔及指令时限共用 main.py 的配置。
SETTLE_TIME_S = 5.0  # 已持续发送空指令、预留给机械臂静置的时间，单位 s
SAMPLE_DURATION_S = 20.0  # 静置后正式采样的时长，单位 s
REST_SPEED_PERCENTILE = 99.0  # 取原始速度码偏离中位码的绝对值百分位数作为停稳半宽，单位 %
MAX_STILL_POSITION_SPAN_CODES = 10  # 逐轴静止核对阈值，单位为 16 位位置反馈码
OUTPUT_DIR = PROJECT_DIR / "logs" / "velocity_calibration"  # 原始反馈按采集时间分目录保存


class Sample(NamedTuple):
    cycle: int
    elapsed_s: float
    joint_id: int
    velocity_code: int
    joint_velocity_rad_s: float
    joint_position_rad: float
    can_cycle: int
    position_code: int


def disable_joints(bus, nodes):
    """准备换模或异常中止时逐轴失能，核对失能应答和独立状态回读。"""
    messages = []
    result = bus.request("disable", (set(nodes), True), messages.append)
    if result.verified != result.nodes or result.queue_error:
        raise ZlgError("六轴标定的失能操作未完整确认。\n" + "\n".join(messages))
    print("已确认失能", ", ".join(f"J{node}" for node in sorted(result.nodes)))


def prepare_mit(bus):
    """逐轴回读采样量程，在失能状态下将需要换模的关节切到 MIT。"""
    enabled, switching = [], []
    limits = {}
    for node in JOINTS:
        mode = bus.read(node, Read.MODE, uninterrupted)
        if mode not in MODE_NAMES:
            raise ZlgError(f"J{node} 模式寄存器值 {mode} 未识别")
        limits[node] = bus.read_limits(node, uninterrupted)
        feedback = bus.read(node, Read.STATUS, uninterrupted)
        if feedback.status == 1:
            enabled.append(node)
        elif feedback.status != 0:
            raise ZlgError(f"J{node} 当前为 {feedback.status_text}，无法开始标定")
        if mode != 1:
            switching.append(node)
    if enabled:
        disable_joints(bus, enabled)
    if switching:
        bus.request("modes", (1, tuple(switching), {}))
    return limits


def capture(bus):
    """控制端续交有效的 MIT 空指令，逐轮收发和采样均由主项目的 CAN 进程完成。"""
    motors = tuple(bus.motors[node] for node in JOINTS)
    expected = dict.fromkeys(JOINTS, Read.STATUS)
    targets = {motor.node: motor.empty_target() for motor in motors}
    # 先清错，在失能状态用空指令替换旧目标，再使能。下一批空指令的回包独立核对使能状态。
    bus.exchange([(motor.command_id, b"\xff" * 7 + b"\xfb") for motor in motors], expected, uninterrupted)
    bus.exchange(tuple(targets.values()), expected, uninterrupted)
    bus.exchange([(motor.command_id, b"\xff" * 7 + b"\xfc") for motor in motors], expected, uninterrupted)

    print(f"六轴 MIT 空指令按主端周期发送，静置 {SETTLE_TIME_S:g} s 后逐轮采样 {SAMPLE_DURATION_S:g} s。")
    start, end = bus.request("start", (CANFD_USE_TX_QUEUE, JOINTS, (SETTLE_TIME_S, SAMPLE_DURATION_S)))
    while True:
        bus.refresh_latest()
        sampled_at = min(motor.feedback_at for motor in motors)
        if sampled_at >= end:
            return start
        bus.cycle(targets, sampled_at, sampled_at + bus.command_max_age, wait_applied=False)


def decode_capture(frames, motors, sample_from):
    """按真实轮号解码标定窗口内的完整六轴回包，时间从正式采样起算。"""
    if not frames:
        raise ValueError("正式采样时段内没有完成六轴采样")
    if len(frames) % (len(JOINTS) * CAPTURED_FEEDBACK.size):
        raise ValueError("标定记录末轮的六轴反馈不完整")
    first_cycle = CAPTURED_FEEDBACK.unpack_from(frames)[0]
    samples = []
    for index, (can_cycle, node, received, data) in enumerate(CAPTURED_FEEDBACK.iter_unpack(frames)):
        round_index, axis_index = divmod(index, len(JOINTS))
        if can_cycle != first_cycle + round_index or node != JOINTS[axis_index]:
            raise ValueError(f"标定记录在 CAN 第 {can_cycle} 轮 J{node} 处的轮号或轴序不连续")
        motor = motors[node]
        feedback = motor.decode_feedback(data)
        ratio = Robot_UR.ratio[node - 1]
        # 原始角度不折返，避免跨越 ±π 时把一个位置码的波动算成整圈。
        samples.append(Sample(round_index + 1, received - sample_from, node,
                              feedback.velocity_code, feedback.frame_velocity / ratio,
                              feedback.position / ratio, can_cycle, feedback.position_code))
    return samples


def save_results(directory, samples, limits):
    """保存原始反馈，按采样更新零偏和停稳半宽，沿用各轴已配置的输出死区。"""
    samples_path = directory / "samples.csv"
    with samples_path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(Sample._fields)
        writer.writerows(samples)
    previous = None
    if VELOCITY_CALIBRATION_PATH.exists():
        previous = MotorVelocityCorrection.load_axes(VELOCITY_CALIBRATION_PATH, JOINTS)
    axes = {}
    for node in JOINTS:
        rows = [sample for sample in samples if sample.joint_id == node]
        codes = np.array([sample.velocity_code for sample in rows])
        median_code = float(np.median(codes))
        bias = median_code - JOINT_VELOCITY_ZERO_CODE
        rest_threshold = float(np.percentile(np.abs(codes - median_code), REST_SPEED_PERCENTILE, method="higher"))
        # 首次采集用实测停稳半宽初始化输出死区，复采沿用文件中的输出死区。
        deadband = rest_threshold if previous is None else previous[node - 1].deadband_codes
        span = int(np.ptp([sample.position_code for sample in rows]))
        still = span <= MAX_STILL_POSITION_SPAN_CODES
        pmax, vmax, _ = limits[node]
        axes[f"J{node}"] = dict(pmax_rad=pmax, vmax_rad_s=vmax,
                                velocity_bias_codes=bias, velocity_deadband_codes=deadband,
                                velocity_rest_threshold_codes=rest_threshold)
        print(f"J{node}  Vmax {vmax:g} rad/s  中位码 {median_code:g}  零偏 {bias:+g} 码"
              f"  输出死区 ±{deadband:g} 码  停稳半宽（P{REST_SPEED_PERCENTILE:g}）±{rest_threshold:g} 码"
              f"  位置峰峰值 {span} 码" + ("" if still else "  超出静止阈值，建议复采"))
    count = len(samples) // len(JOINTS)
    mean_cycle_hz = count / SAMPLE_DURATION_S
    result = dict(velocity_frame=VELOCITY_CALIBRATION_FRAME, feedback_zero_code=JOINT_VELOCITY_ZERO_CODE,
                  axes=axes)
    # 在配置目录写完临时文件后一次替换，主端打开时总能读到完整的一组参数。
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=VELOCITY_CALIBRATION_PATH.parent,
                                prefix=VELOCITY_CALIBRATION_PATH.name + ".", suffix=".tmp", delete=False)
    pending = Path(output.name)
    try:
        with output:
            json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
        pending.replace(VELOCITY_CALIBRATION_PATH)
    finally:
        pending.unlink(missing_ok=True)
    print(f"每轴 {count} 个样本，采样期间平均 {mean_cycle_hz:.1f} 轮/s。")
    print(f"原始数据已保存到 {samples_path}\n速度校准参数已保存到 {VELOCITY_CALIBRATION_PATH}")


def main():
    if not (0 <= SETTLE_TIME_S < inf and 0 < SAMPLE_DURATION_S < inf):
        raise ValueError("静置时间须为非负有限秒数，采样时长须为正的有限秒数")
    if not (0 < REST_SPEED_PERCENTILE <= 100 and 0 <= MAX_STILL_POSITION_SPAN_CODES <= 65535):
        raise ValueError("停稳速度百分位须在 (0, 100] 范围，静止位置阈值须在 0～65535 码范围")
    directory = OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    bus = create_can_bus(raw_velocity=True)
    sample_from = frames = None
    try:
        with ExitStack() as session:
            description = bus.open(listen_only=False)
            session.callback(bus.close)
            print(description)
            directory.mkdir(parents=True, exist_ok=False)
            limits = prepare_mit(bus)
            try:
                sample_from = capture(bus)
                bus.request("finish_capture")
            except BaseException:
                if bus.process is not None:
                    disable_joints(bus, JOINTS)
                raise
            finally:
                if sample_from is not None and bus.process is not None:
                    frames = bus.request("take_capture")
            print("采样完成，六轴 MIT 空指令已停发，末轮反馈为使能。")
    finally:
        # 先结束硬件会话。停发或关通道报错时也保存已完整取回的采样，并继续上报错误。
        if sample_from is not None and frames is not None:
            save_results(directory, decode_capture(frames, bus.motors, sample_from), limits)


if __name__ == "__main__":
    main()
