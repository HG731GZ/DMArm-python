"""主端命令 v3、从端反馈 v5 的大端线格式与校验。"""

from math import isinf
from struct import Struct
from typing import NamedTuple
from zlib import crc32


HEADER = bytes.fromhex("55 AA 55 AA")
FOOTER = b"\r\n\r\n"
COMMAND_VERSION = 3
FEEDBACK_VERSION = 5
BUSINESS, NETWORK_ONLY = 0, 1
MASTER = Struct(">6dB3d6d")
MASTER_EXT = Struct(">BB3Q")
SLAVE_META = Struct(">4B16Q")
SLAVE_VALUES = Struct(">63d")
SLAVE_FRAME_SIZE = 12 + SLAVE_META.size + SLAVE_VALUES.size


class FeedbackTiming(NamedTuple):
    slave_session: int
    fb_seq: int
    echo_master_session: int
    echo_cmd_seq: int
    echo_t1_us: int
    t2_us: int
    t3_us: int
    applied_master_session: int
    applied_cmd_seq: int
    t_apply_us: int
    source_master_session: int
    source_cmd_seq: int
    t_state_us: int
    t_control_us: int
    t_tau_measured_us: int
    t_ddq_us: int


def master_payload(q, dq, grip):
    return MASTER.pack(*q, 1, min(0.99, max(0, grip)), 0, 0, *dq)


def encode_master(payload, kind, session, seq, t1_us):
    body = payload + MASTER_EXT.pack(COMMAND_VERSION, kind, session, seq, t1_us)
    return HEADER + body + crc32(body).to_bytes(4, "big") + FOOTER


def decode_slave(data, kind):
    if len(data) != SLAVE_FRAME_SIZE or not data.startswith(HEADER) or not data.endswith(FOOTER):
        raise ValueError("帧长度或边界错误")
    body = data[4:-8]
    if crc32(body) != int.from_bytes(data[-8:-4], "big"):
        raise ValueError("CRC32 错误")
    version, wire_kind, reference_source, teleop_state, *fields = SLAVE_META.unpack_from(body)
    if version != FEEDBACK_VERSION or wire_kind != kind:
        raise ValueError("版本或模式不符")
    if reference_source > 2 or teleop_state > 2:
        raise ValueError("参考来源或遥操作状态超出协议范围")
    timing = FeedbackTiming(*fields)
    if not timing.slave_session or not timing.fb_seq:
        raise ValueError("从端会话或序号为零")
    if kind == NETWORK_ONLY and (reference_source or teleop_state or any(fields[7:]) or any(body[SLAVE_META.size:])):
        raise ValueError("诊断载荷或采用、采样字段非零")
    if ((any(fields[2:6]) and (not all(fields[2:6]) or timing.t2_us > timing.t3_us))
            or (any(fields[7:10]) and not all(fields[7:10]))):
        raise ValueError("回显或采用事件字段不一致")
    if bool(timing.source_master_session) != bool(timing.source_cmd_seq):
        raise ValueError("主端原始目标的会话与序号不一致")
    values = SLAVE_VALUES.unpack_from(body, SLAVE_META.size)
    if any(map(isinf, values)):
        raise ValueError("业务字段含无效数值")
    # 十组六轴值依次为实际运动、控制参考、主端源目标及三类力矩，最后三个数是夹爪反馈。
    joints = tuple(values[i:i + 6] for i in range(0, 60, 6))
    return (reference_source, teleop_state, *joints, values[60:]), timing
