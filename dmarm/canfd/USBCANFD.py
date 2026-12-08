"""由收发进程独占的 CAN FD 会话、整批应答与失能确认。"""

from contextlib import ExitStack
from math import isfinite
from struct import unpack
from time import monotonic, perf_counter
from typing import NamedTuple

from .DMMotor import DMMotor, MODE_REGISTER, MOTOR_MODELS, PARAM_ID, Read, RegisterReply
from .zlgcan import RX_BATCH, ZlgError
from .zlgcan_win import WindowsCANFD


class OperationInterrupted(Exception):
    """普通操作让出总线，以便处理操作员的停止请求。"""


class JointOverspeed(ZlgError):
    """重力补偿和力反馈同时输出时，主端关节实测速率越限。"""


def uninterrupted():
    """失能和随后的状态回读须一起完成。"""


class DisableResult(NamedTuple):
    nodes: frozenset
    verified: frozenset
    uncertain: frozenset
    queue_error: str


class USBCANFD:
    def __init__(self, sdk_dir, device_index, channel_index, query_timeout=0.5,
                 *, joint_torque_limits):
        self.connection = (sdk_dir, device_index, channel_index)
        self.timeout = query_timeout
        self.resources = ExitStack()
        self.backend = None
        self.started = False
        if len(joint_torque_limits) != 6:
            raise ValueError("电机软件输出力矩上限须按 J1～J6 填写六项")
        self.motors = {i: DMMotor(i, model, limit) for i, (model, limit) in
                       enumerate(zip(MOTOR_MODELS, (*joint_torque_limits, None)), 1)}
        self.feedback_ids = {node: 0x10 + node for node in self.motors}
        self.tool_present = True  # 检测前仍将示教器列入整臂操作。
        self.tool_query_at = None
        self.tx = self.rx = self.failed = 0
        self.on_feedback = None
        self.log_frames = True  # 控制逐帧收发明细，设备状态和故障独立上报

    def set_force_speed_limits(self, limits, motor_ratios):
        if len(limits) != 6 or not all(isfinite(limit) and limit > 0 for limit in limits):
            raise ValueError("力反馈关节限速须按 J1～J6 填写六个正的有限值（rad/s）")
        self.force_speed_limits = tuple((limit, float(ratio)) for limit, ratio in zip(limits, motor_ratios, strict=True))

    def check_force_speed(self, motor):
        if motor.node == 7:
            return
        limit, ratio = self.force_speed_limits[motor.node - 1]
        velocity = motor.feedback.velocity / ratio
        if abs(velocity) > limit:
            raise JointOverspeed(f"J{motor.node} 触发力反馈超速保护，实测 {velocity:+.5f} rad/s，限速 ±{limit:g} rad/s")

    def open(self, listen_only=True):
        with ExitStack() as resources:
            backend = WindowsCANFD(*self.connection, resources)
            backend.open_device()
            self.backend = backend
            self.resources = resources.pop_all()
        try:
            description = backend.configure(listen_only)
            backend.start()
            self.started = True
            for motor in self.motors.values():
                motor.reset_velocity_filter()
            if not listen_only:
                backend.clear_transmit_queue()
        except Exception:
            self.close()
            raise
        return description

    def close(self):
        try:
            if self.started:
                self.backend.reset()
                self.started = False
        finally:
            self.backend.close_device()
            self.started = False
            self.backend = None
            self.resources.close()

    def send(self, frames, *, queued=False):
        count = self.backend.transmit_batch(frames, queued=queued)
        accepted = count if count <= len(frames) else 0
        self.tx += accepted
        if count != len(frames):
            self.failed += len(frames) - accepted
            raise ZlgError(f"FD 发送请求 {len(frames)} 帧，SDK 返回 {count}")
        return count

    def receive(self, expected=None, log=None, *, wait_ms=0, limit=RX_BATCH, check_feedback=None):
        replies = {}
        try:
            frames = self.backend.receive(wait_ms, limit)
        except ZlgError:
            self.failed += 1
            raise
        self.rx += len(frames)
        for frame in frames:
            if log is not None and self.log_frames:
                log(f"RX {frame}")
            if frame.extended or not frame.is_data or len(frame.data) != 8:
                continue
            node = frame.data[0] & 0x0F
            if self.feedback_ids.get(node) != frame.can_id:
                continue
            motor = self.motors[node]
            kind = motor.accept(frame.data, expected.get(motor.node) if expected else None,
                                timestamp_us=frame.timestamp)
            if kind is not None:
                replies[motor.node, kind] = frame.data
                if kind is Read.STATUS:
                    if check_feedback is not None:
                        check_feedback(motor)
                    if self.on_feedback is not None:
                        self.on_feedback(motor)
        return replies

    def exchange(self, frames, expected, checkpoint, log=None, *, disabling=False, queued=False, probe_tool=False,
                 check_feedback=None):
        """清理已到达的接收帧，发送一批，分别匹配这一批各节点的应答。"""
        try:
            self.receive(log=log, check_feedback=check_feedback)
        except (ZlgError, OSError):
            # 接收侧故障时仍投递失能帧，由单独的状态查询确认结果。
            if disabling:
                self.send(frames)
            raise
        checkpoint()
        zero_motor = None
        if len(frames) == 1 and frames[0][1] == b"\xff" * 7 + b"\xfe":
            # 设零应答处于坐标交接处。差分区间从随后单独回读的新位置开始。
            zero_motor = self.motors[frames[0][0] & 0xFF]
            zero_motor.reset_velocity_filter()
        send_started = perf_counter()
        self.send(frames, queued=queued)
        sent_at = perf_counter()
        if log is not None and self.log_frames:
            for can_id, data in frames:
                log(f"TX CAN FD 标准 ID=0x{can_id:X} BRS=1 长度={len(data)} {data.hex(' ').upper()}")
        missing = set(expected.items())
        replies = {}
        deadline = monotonic() + self.timeout
        while monotonic() < deadline:
            try:
                checkpoint()
            except ZlgError as error:
                pending = sorted(node for node, _ in missing)
                raise ZlgError(f"{error}，发送调用 {(sent_at - send_started) * 1000:.1f} ms，"
                               f"发送返回后 {(perf_counter() - sent_at) * 1000:.1f} ms，"
                               f"尚待节点 {pending} 回包") from error
            # 由 SDK 在帧到达时唤醒。短等待使停发请求也能及时接管总线。
            arrived = self.receive(expected, log, wait_ms=1, limit=len(missing), check_feedback=check_feedback)
            replies.update(arrived)
            missing.difference_update(arrived)
            if not missing:
                if zero_motor is not None:
                    zero_motor.reset_velocity_filter()
                return replies
        if probe_tool and not any(node == 7 for node, _ in replies):
            return replies
        self.failed += len(missing)
        detail = "、".join(f"ID {node} {kind.value}" for node, kind in sorted(missing))
        if disabling:
            log(f"失能帧应答超时（{detail}）")
            return replies
        raise ZlgError(f"{detail}应答超时")

    def mark_tool_absent(self):
        self.tool_present = False
        self.tool_query_at = None
        tool = self.motors[7]
        tool.mode = tool.feedback = None
        tool.feedback_at = 0.0
        tool.reset_velocity_filter()

    def exchange_joint_feedback(self, frames, joint_expected, checkpoint, *, tool_requested, queued=False,
                                check_feedback=None):
        """六轴收齐即交付本轮，示教器可在后续轮次回包。"""
        if tool_requested and self.tool_query_at is None:
            self.tool_query_at = perf_counter()
        replies = self.exchange(frames, joint_expected, checkpoint, queued=queued, check_feedback=check_feedback)
        if self.tool_query_at is not None:
            if self.motors[7].feedback_at >= self.tool_query_at:
                self.tool_query_at = None
            elif perf_counter() - self.tool_query_at >= self.timeout:
                self.mark_tool_absent()
        return replies

    def read_pose(self, nodes, checkpoint):
        expected = {n: Read.STATUS for n in nodes if n != 7}
        frames = [(PARAM_ID, Read.STATUS.payload(n)) for n in nodes]
        self.exchange_joint_feedback(frames, expected, checkpoint, tool_requested=7 in nodes)

    def read(self, node, kind, checkpoint, log=None, *, optional_tool=False):
        motor = self.motors[node]
        if optional_tool:
            self.tool_present = True
            self.tool_query_at = None
        if kind is Read.MODE:
            motor.mode = None
        elif kind is Read.STATUS:
            motor.feedback = None
        replies = self.exchange([(PARAM_ID, kind.payload(node))], {node: kind}, checkpoint, log,
                                probe_tool=optional_tool)
        if optional_tool and (node, kind) not in replies:
            self.mark_tool_absent()
            return None
        return motor.mode if kind is Read.MODE else motor.feedback

    def read_limits(self, node, checkpoint):
        limits = tuple(unpack("<f", RegisterReply(0x33, rid).exchange(self, node, checkpoint))[0]
                       for rid in (21, 22, 23))
        try:
            self.motors[node].set_limits(*limits)
        except ValueError as error:
            raise ZlgError(str(error)) from error
        return limits

    def write_modes(self, value, nodes, continuing, checkpoint, log):
        """连续完成寄存器写入、应答核对和回读，未换模轴在两批中继续控制。"""
        writes = {n: bytes((n, 0, 0x55, MODE_REGISTER, value, 0, 0, 0)) for n in nodes}
        for kind, payloads in ((Read.MODE_WRITE, writes), (Read.MODE, {n: Read.MODE.payload(n) for n in nodes})):
            frames = [(PARAM_ID, data) for data in payloads.values()]
            frames.extend(continuing.values())
            expected = dict.fromkeys(nodes, kind)
            expected.update(dict.fromkeys(continuing, Read.STATUS))
            replies = self.exchange(frames, expected, checkpoint, log)
            for n in continuing:
                fb = self.motors[n].feedback
                if fb.status != 1:
                    raise ZlgError(f"ID {n} 反馈退出使能：{fb.status_text}")
            for n in nodes:
                if kind is Read.MODE_WRITE and replies[n, kind] != writes[n]:
                    raise ZlgError(f"ID {n} 模式写入应答不符")
                if kind is Read.MODE and self.motors[n].mode != value:
                    raise ZlgError(f"ID {n} 模式回读为 {self.motors[n].mode}，要求 {value}")

    def send_disable_frames(self, nodes, log):
        frames = [(self.motors[n].command_id, b"\xff" * 7 + b"\xfd") for n in nodes]
        try:
            return self.exchange(frames, dict.fromkeys(nodes, Read.STATUS), uninterrupted, log, disabling=True)
        except (ZlgError, OSError) as error:
            log(f"节点 {list(nodes)} 失能帧收发失败（{error}）")
            return {}

    def disable_nodes(self, nodes, coherent, log, *, batch=False):
        """给每个目标投递失能，并用单独的状态回读确认。"""
        verified, uncertain = set(), set()
        queue_error = ""
        try:
            self.backend.clear_transmit_queue()
        except (ZlgError, OSError) as error:
            queue_error = str(error)
            log(queue_error)
        # 超速时先整批直发已知模式的失能帧，任一节点的回读都在整批下发之后。
        ordered = sorted(nodes)
        batched = [n for n in ordered if batch and coherent and self.motors[n].mode in (1, 2, 3, 4)]
        batch_replies = self.send_disable_frames(batched, log) if batched else {}
        for node in ordered:
            motor = self.motors[node]
            try:
                if not coherent or motor.mode not in (1, 2, 3, 4):
                    mode = self.read(node, Read.MODE, uninterrupted, log, optional_tool=node == 7)
                    if mode is None:
                        raise ZlgError("示教器未应答")
                    if mode not in (1, 2, 3, 4):
                        raise ZlgError(f"ID {node} 模式寄存器值 {mode} 未识别")
                replies = batch_replies if node in batched else self.send_disable_frames((node,), log)
                fb = self.read(node, Read.STATUS, uninterrupted, log, optional_tool=node == 7)
                if fb is None:
                    raise ZlgError("示教器未应答")
                if fb.status != 0:
                    raise ZlgError(f"回读 {fb.status_text}")
            except (ZlgError, OSError) as error:
                uncertain.add(node)
                log(f"ID {node} 失能未确认：{error}")
            else:
                if (node, Read.STATUS) in replies:
                    verified.add(node)
                log(f"ID {node} 失能已回读 0")
        return DisableResult(frozenset(nodes), frozenset(verified), frozenset(uncertain), queue_error)
