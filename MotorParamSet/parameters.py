"""单电机寄存器和操作流程，与 MotorParamSet 的可写范围一致。"""

from math import isfinite
from struct import pack, unpack

from dmarm.canfd.DMMotor import MODE_REGISTER, Read, RegisterReply
from dmarm.canfd.USBCANFD import uninterrupted
from dmarm.canfd.zlgcan import ZlgError


FIELDS = {21: "Pmax", 22: "Vmax", 23: "Tmax", 24: "IBW", 25: "KPASR",
          26: "KIASR", 27: "KPAPR", 28: "KIAPR"}
BAUD_RATES = ("125 kbit/s", "200 kbit/s", "250 kbit/s", "500 kbit/s", "1 Mbit/s",
              "2 Mbit/s", "2.5 Mbit/s", "3.2 Mbit/s", "4 Mbit/s", "5 Mbit/s")


def parse_field(register, text):
    """先按设备的单精度格式校验所有输入，再开始写入。"""
    try:
        value, = unpack("<f", pack("<f", float(text)))
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{FIELDS[register]} 需要有效的单精度数值") from error
    if not isfinite(value):
        raise ValueError(f"{FIELDS[register]} 必须为有限数值")
    if register in (21, 22, 23) and value <= 0:
        raise ValueError(f"{FIELDS[register]} 必须大于 0")
    if register == 24 and not 100 <= value <= 10000:
        raise ValueError("电流带宽须在 100～10000 之间")
    if register in (25, 26, 27, 28) and value < 0:
        raise ValueError(f"{FIELDS[register]} 不能为负数")
    return value


class MotorParamSet:
    def __init__(self, bus):
        self.bus = bus
        self.enabled_node = None

    def status(self, node):
        return self.bus.read(node, Read.STATUS, uninterrupted)

    def read(self, node):
        values = {MODE_REGISTER: self.bus.read_mode(node, uninterrupted)}
        limits = self.bus.read_limits(node, uninterrupted)
        values.update(zip((21, 22, 23), limits))
        for rid in (35, 24, 25, 26, 27, 28, 4, 5):
            data = RegisterReply(0x33, rid).exchange(self.bus, node, uninterrupted)
            values[rid], = unpack("<I" if rid == 35 else "<f", data)
        return values, self.status(node)

    def write(self, node, changes):
        self.bus.require_off(node, uninterrupted)
        for rid, value in changes.items():
            if rid == MODE_REGISTER:
                self.bus.request("modes", (value, (node,), {}))
            else:
                data = pack("<f", value)
                reply = RegisterReply(0x55, rid).exchange(self.bus, node, uninterrupted, data)
                if reply != data:
                    raise ZlgError(f"ID {node} 的 {FIELDS[rid]} 写入应答与发送值不符")
        values, fb = self.read(node)
        for rid, requested in changes.items():
            if values[rid] != requested:
                raise ZlgError(f"ID {node} 寄存器 {rid} 回读为 {values[rid]}，要求 {requested}")
        return values, fb

    def save(self, node):
        self.bus.require_off(node, uninterrupted)
        RegisterReply(0xAA, 1).exchange(self.bus, node, uninterrupted)

    def enable(self, node):
        self.bus.read_mode(node, uninterrupted)
        if self.status(node).status == 1:
            raise ZlgError(f"ID {node} 已使能")
        self.bus.special(node, 0xFB, uninterrupted)
        # 即使使能应答丢失，也须保留节点供失能确认。
        self.enabled_node = node
        self.bus.special(node, 0xFC, uninterrupted)
        fb = self.status(node)
        if fb.status != 1:
            raise ZlgError(f"ID {node} 使能未确认：{fb.status_text}")
        return fb

    def disable(self, node):
        logs = []
        result = self.bus.request("disable", ({node}, False), logs.append)
        if result.uncertain:
            self.enabled_node = node
            raise ZlgError("；".join(logs))
        self.enabled_node = None
        if result.queue_error:
            raise ZlgError(result.queue_error)
        return self.bus.motors[node].feedback

    def zero(self, node):
        self.bus.require_off(node, uninterrupted)
        self.bus.read_mode(node, uninterrupted)
        self.bus.special(node, 0xFE, uninterrupted)
        return self.status(node)
