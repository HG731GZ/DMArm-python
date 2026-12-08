"""主端 CPU 短窗 GRU 和独立于收发、界面、CAN 控制的 5 ms 推理线程。"""

from collections import deque
from contextlib import closing
from enum import IntEnum
from math import isfinite
from threading import Lock, Thread
from typing import NamedTuple

from JointTorqueIdentification import PERIOD_US
from JointTorqueIdentification.history import TorqueHistory, prepare_input
from dmarm.WinCycleTimer import WinCycleTimer
from dmarm.control.HybridFeedback import SourceTracking, TrackingWindow, six_values
from .UdpEventLog import now_us


class MasterTorqueEstimator(TorqueHistory):
    def __init__(self, path, *, angle_start, angle_full, free_zero):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])
        super().__init__(self.session.get_inputs()[0].shape[1])
        self.angle_start, self.angle_full = angle_start, angle_full
        self.free_zero = tuple(six_values("空载外力矩零点", free_zero))

    def predict_residual(self, window):
        return self.session.run(["free_residual_nm"], {"frames": window})[0][0]


class TorqueEstimate(NamedTuple):
    segment: int
    tick_us: int
    fb_seq: int
    values: tuple
    input_at: float  # 该拍实际状态和控制参考中较早的采样时刻，折算到主端 QPC 秒
    tracking: SourceTracking


class TorqueStatus(IntEnum):
    READY = 0
    START = 1
    SEGMENT_CHANGED = 2
    INVALID_INPUT = 3


class SlaveTorque(Thread):
    def __init__(self, link, estimator):
        super().__init__(name="DMArm-从端外力矩")
        self.link, self.estimator = link, estimator
        self.segment = None
        self.output = (None, TorqueStatus.START)
        self.unloaded_baseline = None
        self.frames = deque()
        self.tracking = TrackingWindow(estimator.angle_start, estimator.angle_full, estimator.window_size)
        self.prepared_feedback = (None, None)
        self.lock = Lock()

    def received(self, frame):
        """缓存已接收的业务包，保留整窗和窗首之前的最后一帧。"""
        cutoff = frame.t4_us - self.estimator.window_size * PERIOD_US
        motion = self.tracking.update(frame) if frame.has_torque_inputs else None
        with self.lock:
            self.frames.append((frame, motion))
            while len(self.frames) > 1 and self.frames[1][0].t4_us <= cutoff:
                self.frames.popleft()

    def reset(self, reason):
        self.estimator.reset()
        self.prepared_feedback = (None, None)
        self.segment = None
        self.output = (None, reason)

    def sample(self, frame, motion, tick_us, predict):
        if (frame is None or tick_us - frame.t4_us > self.link.timeout * 1_000_000
                or not frame.has_torque_inputs):
            self.reset(TorqueStatus.INVALID_INPUT)
            return
        if self.segment is not None and frame.torque_segment != self.segment:
            self.reset(TorqueStatus.SEGMENT_CHANGED)
        self.segment = frame.torque_segment
        previous, sample = self.prepared_feedback
        if frame is not previous:
            sample = prepare_input(frame.q, frame.dq, frame.q_source, frame.dq_source, frame.raw_torque)
            self.prepared_feedback = (frame, sample)
        result = self.estimator.append_input(sample, predict=predict)
        if result is not None:
            # 第二项是电机侧实测减空载，取反得到环境作用于从端关节的力矩。
            values = tuple(-result[1])
            if not all(map(isfinite, values)):
                self.output = (None, TorqueStatus.INVALID_INPUT)
                return
            timing = frame.timing
            # 重复发布或重复推理时，保留源采样已经经过的时间，供回放限制指令有效期。
            age_us = timing.t3_us - min(timing.t_state_us, timing.t_control_us)
            estimate = TorqueEstimate(self.segment, tick_us, timing.fb_seq, values, (frame.t4_us - age_us) / 1e6, motion)
            self.output = (estimate, TorqueStatus.READY)

    def raw_snapshot(self):
        # 先取已发布的结果，再取反馈快照，避免以更新的结果去匹配较旧的反馈帧。
        estimate, status = self.output
        frame = self.link.fresh_feedback()
        if frame is None or not frame.has_torque_inputs:
            return frame, None, TorqueStatus.INVALID_INPUT
        if estimate is None:
            return frame, None, status
        if estimate.segment != frame.torque_segment:
            return frame, None, TorqueStatus.SEGMENT_CHANGED
        return frame, estimate, TorqueStatus.READY

    def set_unloaded(self):
        """用点击时的原始六轴估计替换本连接、当前从端会话的空载零点。"""
        frame, estimate, _ = self.raw_snapshot()
        if estimate is not None:
            self.unloaded_baseline = (frame.timing.slave_session, estimate.values)
        return estimate

    def snapshot(self):
        frame, estimate, status = self.raw_snapshot()
        baseline = self.unloaded_baseline
        if estimate is not None:
            zero = (baseline[1] if baseline is not None and baseline[0] == frame.timing.slave_session
                    else self.estimator.free_zero)
            values = tuple(value - offset for value, offset in zip(estimate.values, zero))
            estimate = estimate._replace(values=values)
        return frame, estimate, status

    def advance(self, deadline):
        """按固定网格选当拍已到达的包。短暂迟醒只补运动历史，网络只算最新一拍。"""
        with self.lock:
            elapsed = now_us() - deadline
            if elapsed < 0:
                return deadline
            last = deadline + elapsed // PERIOD_US * PERIOD_US
            first = max(deadline, last - (self.estimator.window_size - 1) * PERIOD_US)
            slots = []
            for tick in range(first, last + 1, PERIOD_US):
                while len(self.frames) > 1 and self.frames[1][0].t4_us <= tick:
                    self.frames.popleft()
                pair = self.frames[0] if self.frames and self.frames[0][0].t4_us <= tick else (None, None)
                slots.append((tick, *pair))
        # 最多补满整个窗口，旧样本自然移出；补算期间仍可读取同段的上一份估计。
        for tick, frame, motion in slots:
            self.sample(frame, motion, tick, predict=(tick == last))
        return last + PERIOD_US

    def run(self):
        with closing(WinCycleTimer()) as timer:
            deadline = now_us()
            try:
                while not self.link.stopping.is_set():
                    timer.wait_until(deadline / 1e6)
                    deadline = self.advance(deadline)
            finally:
                self.reset(TorqueStatus.START)
