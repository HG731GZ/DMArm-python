"""逐轮约束反馈分量的回送能量，用 CAN 已编码指令和电机编码器位移结算。"""

from math import isfinite
from struct import Struct
from typing import NamedTuple

from .zlgcan import ZlgError


class FeedbackPort(NamedTuple):
    base_codes: tuple  # 本拍仅含重力和已选摩擦补偿的六个 MIT 力矩码
    capacity_j: float
    estimate_tick_us: int  # 混合反馈所用推理拍，独立阻抗模式取 0
    valid_until: float
    shadow_codes: tuple | None = None  # 关反馈时的候选总力矩码，仅供影子端口结算
    limit_enabled: bool = True  # 关闭限幅时仍按完整反馈分量结算


class EnergyObservation(NamedTuple):
    sequence: int
    estimate_tick_us: int
    shadow: bool
    rounds: int
    limited_rounds: int
    balance_j: float
    scale: float
    booked_work_j: float
    removed_work_j: float
    motor_torques: tuple
    requested_feedback: tuple
    feedback_torques: tuple  # 电机侧，与电机位移功共轭

    def pack(self):
        return PORT_IMAGE.pack(*self[:9], *self.motor_torques, *self.requested_feedback, *self.feedback_torques)

    @classmethod
    def unpack(cls, image, offset):
        values = PORT_IMAGE.unpack_from(image, offset)
        return cls(*values[:9], values[9:15], values[15:21], values[21:27]) if values[0] else None


PORT_IMAGE = Struct("<2Q?2Q22d")
EMPTY_PORT_IMAGE = bytes(PORT_IMAGE.size)


class PortRound(NamedTuple):
    before: tuple
    requested: tuple
    effective: tuple
    totals: tuple
    scale: float


class FeedbackEnergy:
    def __init__(self):
        self.balance = 0.0
        self.clear()

    def clear(self):
        """撤力后清除正的储能，切换或重新使能不能凭空抹去已发生的透支。"""
        self.balance = min(self.balance, 0.0)
        self.previous = None
        self.observation = None
        self.rounds = self.limited_rounds = 0
        self.booked_work = self.removed_work = 0.0

    def prepare(self, frames, motors, port, horizon):
        """按本批指令的剩余有效期预留正功，只用已经收到的能量。"""
        requested, deltas, powers = [], [], []
        for i, (motor, (_, payload), base) in enumerate(zip(motors, frames, port.base_codes)):
            code = motor.payload_torque_code(payload) if port.shadow_codes is None else port.shadow_codes[i]
            delta = code - base
            torque = delta * (2 * motor.max_torque / 4095)
            deltas.append(delta)
            requested.append(torque)
            powers.append(torque * motor.feedback.velocity)
        if not all(map(isfinite, powers)) or horizon <= 0:
            raise ZlgError("反馈能量端口的实测速率无效或该批输入已过期")
        positive_j = sum(max(power, 0.0) for power in powers) * horizon
        scale = 1.0
        if port.limit_enabled:
            scale = min(1.0, max(0.0, self.balance) / positive_j) if positive_j > 0 else float(self.balance >= 0)
        guarded = list(frames)
        effective, totals = [], []
        for i, (motor, base, delta, power) in enumerate(zip(motors, port.base_codes, deltas, powers)):
            if power > 0:
                delta = int(delta * scale)  # 向补偿基准码取整，不因量化超支
            elif port.limit_enabled and power == 0 and self.balance < 0:
                delta = 0  # 已有透支时，零速样本撤去静态反馈
            code = base + delta
            if port.shadow_codes is None and delta != deltas[i]:
                can_id, data = frames[i]
                guarded[i] = can_id, motor.with_torque_code(data, code)
            effective.append(delta * (2 * motor.max_torque / 4095))
            totals.append(motor.torque_value(code))
        return tuple(guarded), PortRound(tuple(m.feedback.position for m in motors), tuple(requested),
                                         tuple(effective), tuple(totals), scale)

    def confirm(self, packet, motors, command):
        """以实发码和本轮实际位移结算；新旧指令交接取两者较大的分轴功。"""
        previous = self.previous if self.previous is not None else (0.0,) * 6
        steps = tuple(m.feedback.position - q for m, q in zip(motors, packet.before))
        work = sum(max(old * dq, new * dq) for old, new, dq in zip(previous, packet.effective, steps))
        self.balance = min(command.port.capacity_j, self.balance - work)
        self.booked_work += work
        self.removed_work += sum(max(0.0, (req - sent) * dq)
                                 for req, sent, dq in zip(packet.requested, packet.effective, steps))
        self.rounds += 1
        self.limited_rounds += packet.requested != packet.effective
        self.previous = packet.effective
        self.observation = EnergyObservation(command.sequence, command.port.estimate_tick_us,
                                            command.port.shadow_codes is not None, self.rounds,
                                            self.limited_rounds, self.balance, packet.scale, self.booked_work,
                                            self.removed_work, packet.totals, packet.requested, packet.effective)

    def withdraw(self, before, motors):
        """首次无反馈指令回包时补记上一批可能做的正功，再清空可用储能。"""
        self.balance -= sum(max(0.0, torque * (m.feedback.position - q))
                            for torque, q, m in zip(self.previous, before, motors))
        self.clear()
