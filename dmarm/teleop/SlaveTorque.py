"""主端 CPU 短窗 GRU 和独立于收发、界面、CAN 控制的 5 ms 推理线程。"""

from contextlib import closing
from threading import Thread
from typing import NamedTuple

from JointTorqueIdentification import PERIOD_US
from JointTorqueIdentification.history import TorqueHistory
from dmarm.WinCycleTimer import WinCycleTimer
from .UdpEventLog import now_us


class MasterTorqueEstimator(TorqueHistory):
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path.read_bytes(), options, providers=["CPUExecutionProvider"])
        super().__init__(self.session.get_inputs()[0].shape[1])

    def predict_residual(self, window):
        return self.session.run(["free_residual_nm"], {"frames": window})[0][0]


class TorqueEstimate(NamedTuple):
    segment: int
    tick_us: int
    fb_seq: int
    expires_us: int
    values: tuple


class SlaveTorque(Thread):
    def __init__(self, link, estimator):
        super().__init__(name="DMArm-从端外力矩")
        self.link, self.estimator = link, estimator
        self.segment = self.latest = None

    def sample(self, frame, tick_us, missed):
        if frame is None or not frame.has_torque_inputs or tick_us > frame.torque_expires_us:
            self.segment = self.latest = None
            return
        if missed or frame.torque_segment != self.segment:
            self.estimator.reset()
            self.latest = None
            self.segment = frame.torque_segment
        result = self.estimator.update(frame.q, frame.dq, frame.q_source, frame.dq_source, frame.raw_torque)
        if result is not None:
            # 第二项是电机侧实测减空载，取反得到环境作用于从端关节的力矩。
            self.latest = TorqueEstimate(self.segment, tick_us, frame.timing.fb_seq,
                                         frame.torque_expires_us, tuple(-result[1]))

    def for_frame(self, frame):
        estimate = self.latest
        if (frame is not None and estimate is not None and frame.has_torque_inputs
                and estimate.segment == frame.torque_segment and estimate.fb_seq <= frame.timing.fb_seq
                and now_us() <= min(frame.torque_expires_us, estimate.expires_us)):
            return estimate
        return None

    def run(self):
        with closing(WinCycleTimer()) as timer:
            deadline = now_us()
            try:
                while not self.link.stopping.is_set():
                    timer.wait_until(deadline / 1e6)
                    frame = self.link.fresh_feedback()
                    tick = now_us()
                    skipped = max(0, (tick - deadline) // PERIOD_US)
                    self.sample(frame, tick, skipped > 0)
                    deadline += (skipped + 1) * PERIOD_US
            finally:
                self.latest = None
