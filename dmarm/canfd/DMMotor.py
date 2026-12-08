"""达妙电机的只读请求、反馈解码及原 UR 主端的控制载荷编码。"""

from enum import Enum
import json
from math import ceil, floor, isfinite, nan
import struct
from time import perf_counter
from typing import NamedTuple

PARAM_ID = 0x7FF
MODE_REGISTER = 10
MODE_NAMES = {1: "MIT", 2: "PV", 3: "速度", 4: "PVT"}
STATUS_NAMES = {
    0: "失能", 1: "使能", 8: "超压", 9: "欠压", 10: "过流", 11: "MOS过热",
    12: "线圈过热", 13: "通讯丢失", 14: "过载",
}

# 现场从寄存器 21～23 逐台核对，单位依次为 rad、rad/s、N·m。
LIMITS = {4340: (6.5, 5, 28), 4310: (6.5, 5, 10), 3507: (12.566, 50, 5)}
MOTOR_MODELS = (4340, 4340, 4340, 4310, 4310, 4310, 3507)
JOINT_VELOCITY_ZERO_CODE = 2047  # J1～J6 静止速度反馈的中心码，每码仍为 V_MAX / 2048 rad/s。
VELOCITY_HALF_RANGE_CODES = 2048  # 12 位反馈速度的半量程码数。
VELOCITY_CALIBRATION_FRAME = "电机反馈码"


class Read(Enum):
    MODE = "模式"
    STATUS = "状态"
    MODE_WRITE = "模式写入应答"

    def payload(self, node):
        if self is Read.MODE:
            return bytes((node, 0, 0x33, MODE_REGISTER, 0, 0, 0, 0))
        if self is Read.STATUS:
            return bytes((node, 0, 0xCC, 0))
        raise ValueError("模式写入需要目标值")


class RegisterReply(NamedTuple):
    """参数应答头，匹配同一节点的操作码和寄存器号。"""

    opcode: int
    register: int

    @property
    def value(self):
        return f"寄存器 {self.register}（0x{self.opcode:02X}）"

    def exchange(self, bus, node, checkpoint, data=bytes(4), log=None):
        frame = bytes((node, 0, self.opcode, self.register)) + data
        replies = bus.exchange([(PARAM_ID, frame)], {node: self}, checkpoint, log)
        return replies[node, self][4:]


class MotorVelocityCorrection(NamedTuple):
    """电机速度反馈的零偏、输出死区及静止噪声半宽（码），以及采样时的位置和速度量程。"""

    bias_codes: float
    deadband_codes: float
    pmax_rad: float
    vmax_rad_s: float
    rest_threshold_codes: float | None = None  # 旧文件仅有输出死区，复采时沿用该值并补齐停稳半宽。

    def apply(self, centered_code):
        residual = centered_code - self.bias_codes
        return 0.0 if abs(residual) <= self.deadband_codes else residual

    @classmethod
    def load_axes(cls, path, nodes):
        """按节点读取码值参数及校准量程。"""
        try:
            with path.open(encoding="utf-8") as source:
                result = json.load(source)
            if (result["velocity_frame"] != VELOCITY_CALIBRATION_FRAME
                    or result["feedback_zero_code"] != JOINT_VELOCITY_ZERO_CODE):
                raise ValueError(f"需要 {VELOCITY_CALIBRATION_FRAME} 参数和反馈中心码 {JOINT_VELOCITY_ZERO_CODE}")
            corrections = []
            for node in nodes:
                axis = result["axes"][f"J{node}"]
                bias = axis["velocity_bias_codes"]
                deadband = axis["velocity_deadband_codes"]
                if not (isfinite(bias) and isfinite(deadband) and deadband >= 0):
                    raise ValueError(f"J{node} 的零偏须为有限值，死区半宽须为非负有限值")
                rest_threshold = None
                if "velocity_rest_threshold_codes" in axis:
                    rest_threshold = axis["velocity_rest_threshold_codes"]
                    if type(rest_threshold) not in (int, float) or not isfinite(rest_threshold) or rest_threshold < 0:
                        raise ValueError(f"J{node} 的停稳速度半宽须为非负有限码值")
                pmax, vmax = axis["pmax_rad"], axis["vmax_rad_s"]
                if not all(isfinite(limit) and limit > 0 for limit in (pmax, vmax)):
                    raise ValueError(f"J{node} 的校准 Pmax 和 Vmax 须为正的有限值")
                corrections.append(cls(bias, deadband, pmax, vmax, rest_threshold))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"速度校准文件 {path.name} 无效：{error}") from error
        return tuple(corrections)


class Feedback(NamedTuple):
    position: float
    frame_velocity: float  # 速度码按会话校准设置换算的电机侧 v，单位 rad/s
    torque: float
    mos: int
    rotor: int
    status: int
    position_code: int | None  # CAN 反馈帧中的 16 位位置码，旧日志可缺原始码。
    velocity_code: int | None  # CAN 反馈帧中的 12 位无符号原始速度码。
    torque_code: int | None  # CAN 反馈帧中的 12 位无符号原始力矩码。
    position_velocity: float = nan  # 电机侧位置差分估速 dq，单位 rad/s
    position_velocity_weight: float = 0.0  # 位置差分估速的采信权重，范围 0～1
    rx_timestamp_us: int | None = None  # 本帧的 CAN FD 板卡接收时间，单位 μs
    vmax: float = nan  # 解码本帧所用的电机速度量程，单位 rad/s

    @property
    def velocity(self):
        """控制、显示及 UDP 共用的电机侧速度，单位 rad/s。"""
        weight = self.position_velocity_weight
        if weight == 0:
            return self.frame_velocity
        return (1 - weight) * self.frame_velocity + weight * self.position_velocity

    @property
    def status_text(self):
        return f"0x{self.status:X} {STATUS_NAMES.get(self.status, '未知')}"

    @property
    def grip_force(self):
        return max(0.0, -self.torque / 0.01)


class DMMotor:
    def __init__(self, node, model, output_limit=None):
        self.node = node
        self.velocity_zero_code = 2048 if node == 7 else JOINT_VELOCITY_ZERO_CODE
        self.velocity_correction = None
        self.apply_velocity_correction = False
        self.velocity_filter = None
        if node == 7 and output_limit is None:
            output_limit = LIMITS[model][2]
        if output_limit is None or not isfinite(output_limit) or output_limit <= 0:
            raise ValueError(f"ID {node} 软件输出力矩上限须为正的有限值（N·m）")
        self.configured_output_limit = output_limit
        self.preset_limits = LIMITS[model]
        self.set_limits(*self.preset_limits)
        self.mode = None
        self.feedback = None
        self.feedback_at = 0.0

    def set_limits(self, position, velocity, torque):
        """按本机寄存器量程编解码，同时保留配置的软件力矩上限。"""
        if not all(isfinite(v) and v > 0 for v in (position, velocity, torque)):
            raise ValueError(f"ID {self.node} 的位置、速度、力矩量程须为正的有限值")
        self.max_position, self.max_velocity, self.max_torque = position, velocity, torque
        self.rad_per_position_code = position / 32768
        self.reset_velocity_filter()
        self.output_limit = min(self.configured_output_limit, torque)
        self.min_torque_code = ceil(self.torque_scale(-self.output_limit))
        self.max_torque_code = floor(self.torque_scale(self.output_limit))
        if self.min_torque_code > self.max_torque_code:
            raise ValueError(f"ID {self.node} 输出上限内没有可发送的 MIT 力矩码")

    def reset_velocity_filter(self):
        """位置原点或量程重新确定后，从下一个反馈位置重新起算。"""
        if self.velocity_filter is not None:
            self.velocity_filter.reset()

    def limit_mismatches(self):
        """按寄存器的单精度分辨率比较实际量程、型号预设和逐轴校准记录。"""
        limits = (self.max_position, self.max_velocity, self.max_torque)
        cal = self.velocity_correction
        recorded = (cal.pmax_rad, cal.vmax_rad_s, None) if cal else (None, None, None)
        label = "夹钳" if self.node == 7 else f"J{self.node}"
        differences = []
        for name, unit, actual, preset, saved in zip(
                ("Pmax", "Vmax", "Tmax"), ("rad", "rad/s", "N·m"), limits, self.preset_limits, recorded):
            # 预设可能是十进制小数，回读值已按设备的 float32 舍入。
            same_preset = struct.pack("<f", actual) == struct.pack("<f", preset)
            if same_preset and (saved is None or struct.pack("<f", saved) == struct.pack("<f", actual)):
                continue
            line = f"{label} {name}（{unit}）：设备 {actual:.9g}，预设 {preset:.9g}"
            differences.append(line if saved is None else f"{line}，校准 {saved:.9g}")
        return differences

    @property
    def mode_text(self):
        if self.mode is None:
            return "—"
        return MODE_NAMES.get(self.mode, f"未知({self.mode})")

    @staticmethod
    def feedback_velocity_code(data):
        """从运动反馈帧取出 12 位原始速度码。"""
        return (data[3] << 4) | (data[4] >> 4)

    @property
    def velocity_center_code(self):
        """按反馈解码的会话设置计入零偏，给出原始速度码的零速中心。"""
        bias = self.velocity_correction.bias_codes if self.apply_velocity_correction else 0.0
        return self.velocity_zero_code + bias

    @property
    def rest_velocity_code_range(self):
        """给出静止标定的原始速度噪声带（含两端），供助力筛选速度峰值和反向读数。"""
        calibration = self.velocity_correction
        if calibration is None or calibration.rest_threshold_codes is None:
            raise ValueError(f"速度校准文件的 J{self.node} 缺少 velocity_rest_threshold_codes，"
                             "请填写停稳速度半宽或重新采集速度校准")
        center = self.velocity_center_code
        return center - calibration.rest_threshold_codes, center + calibration.rest_threshold_codes

    def decode_feedback(self, data, timestamp_us=None):
        """从同帧取出原始码。在线反馈带板卡时刻，单帧标定解码只换算速度码。"""
        position_code = (data[1] << 8) | data[2]
        velocity_code = self.feedback_velocity_code(data)
        torque_code = ((data[4] & 15) << 8) | data[5]
        centered_code = velocity_code - self.velocity_zero_code
        if self.apply_velocity_correction:
            centered_code = self.velocity_correction.apply(centered_code)
        velocity = centered_code * self.max_velocity / VELOCITY_HALF_RANGE_CODES
        dq, weight = nan, 0.0
        if self.velocity_filter is not None and timestamp_us is not None:
            dq, weight = self.velocity_filter.update(position_code, timestamp_us,
                                                     self.rad_per_position_code, self.max_velocity)
        return Feedback(
            (position_code - 32768) * self.rad_per_position_code,
            velocity,
            (torque_code - 2048) * self.max_torque / 2048,
            data[6], data[7], data[0] >> 4, position_code, velocity_code, torque_code,
            dq, weight, timestamp_us, self.max_velocity,
        )

    def accept(self, data, expected=None, *, timestamp_us):
        """由总线按反馈 ID 和帧格式分发；参数应答与运动反馈分别解析。"""
        if (data[0] & 0x0F) != self.node:
            return None
        if data[0] == self.node and data[1] == 0 and data[2] in (0x33, 0x55, 0xAA):
            if isinstance(expected, RegisterReply) and (data[2], data[3]) == expected:
                return expected
            if expected is Read.MODE_WRITE and data[2:4] == bytes((0x55, MODE_REGISTER)):
                return Read.MODE_WRITE
            if expected is Read.MODE and data[:4] == bytes((self.node, 0, 0x33, MODE_REGISTER)):
                self.mode = int.from_bytes(data[4:], "little")
                return Read.MODE
            return None
        # 新鲜度使用主机单调时钟，位置差分使用板卡对每条回包的时间戳。
        self.feedback_at = perf_counter()
        self.feedback = self.decode_feedback(data, timestamp_us)
        return Read.STATUS

    @property
    def command_id(self):
        return self.node + {1: 0, 2: 0x100, 3: 0x200, 4: 0x300}[self.mode]

    def empty_target(self):
        """按原主端生成当前模式的空指令，位置、限速、力矩和增益均为零。"""
        if self.mode == 1:
            data = self.encode_mit(0, 0, 0, 0, 0)
        elif self.mode == 2:
            data = self.encode_pv(0, 0)
        elif self.mode == 4 and self.node == 7:
            data = self.encode_pvt(0, 0, 0)
        else:
            raise ValueError(f"ID {self.node} 不支持以 {self.mode_text} 模式发送控制指令")
        return self.command_id, data

    def torque_scale(self, torque):
        return (torque + self.max_torque) * 4095 / (2 * self.max_torque)

    def torque_code(self, torque):
        code = int(self.torque_scale(torque))
        # 已发送力矩作为首帧起点时，避免浮点往返把同一力矩降到相邻码。
        if self.torque_value(code + 1) == torque:
            code += 1
        return max(self.min_torque_code, min(self.max_torque_code, code))

    def feedback_target_code(self, base, total, feedback_limit):
        """将候选总指令编码，连同总限幅后的码差也限制在本轴反馈上限内。"""
        max_delta = floor(feedback_limit * 4095 / (2 * self.max_torque))
        return max(base - max_delta, min(base + max_delta, self.torque_code(total)))

    @staticmethod
    def payload_torque_code(payload):
        return ((payload[6] & 15) << 8) | payload[7]

    @staticmethod
    def with_torque_code(payload, code):
        """只替换 MIT 帧末尾的十二位力矩，保留位置、速度和增益字段。"""
        return payload[:6] + bytes(((payload[6] & 0xf0) | (code >> 8), code & 0xff))

    def torque_value(self, code):
        """按 MIT 指令量程还原实际下发的 12 位力矩字段。"""
        return (2 * code - 4095) * self.max_torque / 4095

    def joint_command_value(self, mode, data):
        """从已确认的关节批次取实际 MIT 力矩或 PV 位置。"""
        if mode == 1:
            return self.torque_value(self.payload_torque_code(data))
        return struct.unpack_from("<f", data)[0]

    def encode_mit(self, position, velocity, torque, kp, kd):
        """按电机协议量程编码 MIT 目标，返回八字节载荷。"""
        p = int((position + self.max_position) * 65535 / (2 * self.max_position))
        v = int((velocity + self.max_velocity) * 4095 / (2 * self.max_velocity))
        t = self.torque_code(torque)
        k = int(kp * 4095 / 500)
        d = int(kd * 4095 / 5)
        return p.to_bytes(2, "big") + ((v << 12) | k).to_bytes(3, "big") + ((d << 12) | t).to_bytes(3, "big")

    @staticmethod
    def encode_pv(position, velocity_limit):
        return struct.pack("<ff", position, velocity_limit)

    @staticmethod
    def encode_pvt(position, velocity_limit, torque_limit):
        """按原夹钳的位置上限和速度、电流比例编码。"""
        velocity = min(5000, int(velocity_limit * 100))
        current = min(5000, int(abs(torque_limit) * 1800))
        return struct.pack("<fHH", min(position, 2.35), velocity, current)
