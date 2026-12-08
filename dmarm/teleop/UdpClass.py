"""主端 UDP 套接字、独立接收线程和正常发布的预测器历史。"""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from secrets import randbelow
import socket
from threading import Event, Lock, Thread
from time import perf_counter, time

from .SlaveTorque import SlaveTorque
from .UdpEventLog import SocketEvent, UdpEventLog, now_us
from .UdpProtocol import BUSINESS, NETWORK_ONLY, FeedbackTiming, decode_slave, encode_master


def next_deadline(deadline, period):
    """沿 UDP 发布的原定时轴前进，跳过已经错过的时隙。"""
    return deadline + (int((perf_counter() - deadline) / period) + 1) * period


@dataclass(frozen=True)
class MasterCommand:
    sent_at: float  # 成功发送后的主端 QPC 时刻，单位 s
    q: tuple


@dataclass(frozen=True)
class SlaveFrame:
    reference_source: int
    teleop_state: int
    q: tuple
    dq: tuple
    ddq: tuple
    q_ref: tuple
    dq_ref: tuple
    q_source: tuple
    dq_source: tuple
    command_torque: tuple
    measured_torque: tuple  # 从端补偿实测关节力矩，按 J1～J6 排列，单位 N·m
    raw_torque: tuple
    grip: tuple
    received: float  # 与 t4_us 同次采样的主端 QPC 时刻，单位 s
    wall_time: float
    generation: int
    timing: FeedbackTiming
    t4_us: int
    torque_segment: int = 0

    @property
    def has_motion(self):
        return bool(self.timing.t_state_us) and all(map(isfinite, self.q)) and all(map(isfinite, self.dq))

    @property
    def has_torque_inputs(self):
        return (self.reference_source != 0 and self.has_motion and 0 < self.timing.t_control_us <= self.timing.t3_us
                and self.timing.t_state_us <= self.timing.t3_us
                and all(map(isfinite, self.q_source + self.dq_source + self.raw_torque)))


class FeedbackOrder:
    def __init__(self):
        self.session = 0
        self.retired = set()
        self.seen = set()
        self.highest = 0

    def classify(self, session, seq):
        if session != self.session:
            if session in self.retired:
                return "old_session"
            self.retired.add(self.session)
            self.session = session
            self.seen.clear()
            self.highest = 0
        if seq in self.seen:
            return "duplicate"
        self.seen.add(seq)
        if seq < self.highest:
            return "reordered"
        self.highest = seq
        return "new"


class UdpClass(Thread):
    def __init__(self, local, peer, timeout, *, command_history_s, kind=BUSINESS,
                 directory=None, session_changed=None, torque_estimator=None):
        super().__init__(name="DMArm-UDP")
        self.peer, self.timeout, self.kind = peer, timeout, kind
        self.latest = None
        self.error = ""
        self.rx = self.rejected = self.tx = 0
        self.order = FeedbackOrder()
        self.session_changed = session_changed
        self.command_history_s = command_history_s
        self.send_lock = Lock()
        self.session_lock = Lock()
        self.history = (0, ())
        self.cmd_seq = 0
        self.commands = deque()
        self.stopping = Event()
        self.overspeed_watch = None
        self.torque = SlaveTorque(self, torque_estimator) if torque_estimator is not None else None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(local)
            self.sock.settimeout(0.05)
            self.log = UdpEventLog(directory, kind, self.sock.getsockname(), peer) if kind == NETWORK_ONLY else None
        except OSError:
            self.sock.close()
            raise

    def start(self):
        if self.log is not None:
            self.log.start()
        super().start()
        if self.torque is not None:
            self.torque.start()

    def run(self):
        try:
            self.receive_frames()
        finally:
            with self.send_lock:
                self.stopping.set()
                self.sock.close()

    def watch_overspeed(self, generation):
        """关联当前 CAN 会话，同一 UDP 连接切换力反馈模式时保留原停机代次。"""
        if self.overspeed_watch is None or self.overspeed_watch[0] is not generation:
            self.overspeed_watch = generation, generation.value

    @property
    def overspeed_tripped(self):
        watch = self.overspeed_watch
        return watch is not None and watch[0].value != watch[1]

    def receive_frames(self):
        generation = 0
        torque_segment = 0
        while not self.stopping.is_set() and not self.error and not self.overspeed_tripped:
            try:
                data, source = self.sock.recvfrom(65535)
                t4 = now_us()
                received, wall_time = t4 / 1_000_000, time()
            except socket.timeout:
                continue
            except OSError as error:
                # Windows 将对端尚未绑定端口产生的 ICMP 通知交给下一次 UDP 接收。
                if error.winerror == 10054:
                    continue
                self.error = f"UDP 接收失败：{error}"
                return
            timing = None
            if source != self.peer:
                status = "端点不符"
            else:
                try:
                    values, timing = decode_slave(data, self.kind)
                except ValueError as error:
                    status = str(error)
                else:
                    # 切换会话与反馈分发互斥；套接字发送期间接收线程仍可继续取包。
                    with self.session_lock:
                        session = self.history[0]
                        if session and timing.echo_master_session not in (0, session):
                            status = "old_echo_session"
                        else:
                            previous = self.order.session
                            status = self.order.classify(timing.slave_session, timing.fb_seq)
                            if self.order.session != previous and self.session_changed is not None:
                                self.session_changed("从端", session, self.order.session)
                        if status == "new" and self.kind == BUSINESS:
                            last = self.latest
                            if (last is None or last.timing.slave_session != timing.slave_session
                                    or received - last.received > self.timeout):
                                generation += 1
                            # 在接收端识别真实缺包；两次推理之间正常到达多个包仍属连续。
                            if (last is None or last.generation != generation or timing.fb_seq != last.timing.fb_seq + 1
                                    or values[:2] != (last.reference_source, last.teleop_state)
                                    or not last.has_torque_inputs):
                                torque_segment += 1
                            self.latest = SlaveFrame(*values, received, wall_time, generation, timing, t4, torque_segment)
                            if self.torque is not None:
                                self.torque.received(self.latest)
            if status == "new":
                self.rx += 1
            else:
                self.rejected += 1
            if self.log is not None:
                self.log.record(SocketEvent("rx", t4, source, data, status, feedback=timing))

    def fresh_feedback(self):
        frame = self.latest
        if (frame and not self.stopping.is_set() and not self.error and not self.overspeed_tripped
                and perf_counter() - frame.received <= self.timeout):
            return frame
        return None

    def feedback_sample(self):
        """取同一连续段的反馈、已应用空载零点的外力矩和辨识状态。"""
        if self.torque is None:
            return self.fresh_feedback(), None, None
        return self.torque.snapshot()

    def fresh(self):
        """控制与跟随只使用含完整实际位置、速度的新鲜反馈。"""
        frame = self.fresh_feedback()
        return frame if frame is not None and frame.has_motion else None

    def start_publishing(self):
        with self.send_lock, self.session_lock:
            self.cmd_seq = 0
            session = randbelow(2**64 - 1) + 1
            self.history = session, ()
            if self.session_changed is not None:
                self.session_changed("主端", session, self.order.session)
            return session

    def send(self, payload, session, q=None):
        """单一发布者提交原载荷；与停止操作互斥，成功发送才记录。"""
        with self.send_lock:
            if not session or session != self.history[0] or self.stopping.is_set():
                return None
            seq = self.cmd_seq + 1
            t1 = now_us()
            data = encode_master(payload, self.kind, session, seq, t1)
            if self.overspeed_tripped:
                return None
            try:
                self.sock.sendto(data, self.peer)
            except OSError as error:
                if self.log is not None:
                    self.log.record(SocketEvent("tx_error", t1, self.peer, data, str(error), session, seq))
                raise
            sent_at = perf_counter()
            self.cmd_seq = seq
            self.tx += 1
            if self.log is not None:
                self.log.record(SocketEvent("tx", t1, self.peer, data, "sent", session, seq))
            if self.kind == BUSINESS:
                self.commands.append(MasterCommand(sent_at, tuple(q)))
                cutoff = sent_at - self.command_history_s
                # 保留截止时刻之前的最后一条指令，覆盖零阶保持区间。
                while len(self.commands) > 1 and self.commands[1].sent_at < cutoff:
                    self.commands.popleft()
                self.history = session, tuple(self.commands)
            return data

    def stop_publishing(self):
        with self.send_lock, self.session_lock:
            self.commands.clear()
            self.history = 0, ()

    def close(self):
        self.stopping.set()
        if self.torque is not None:
            self.torque.join()
        self.join()
        if self.log is not None:
            self.log.close()
