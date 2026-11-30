"""ZLG CAN FD 接收记录、SDK 函数绑定和返回值检查。"""

from typing import NamedTuple

DEVICE_TYPE = 43  # USBCANFD-100U-mini
TYPE_CANFD = 1
RX_BATCH = 128


class ZlgError(RuntimeError):
    """保留失败的 SDK 操作及其原始返回值。"""


def bind(lib, name, result, *parameters):
    function = getattr(lib, name)
    function.restype = result
    function.argtypes = parameters


def check(step, result):
    if result != 1:
        raise ZlgError(f"{step} 失败，返回值 {result}")


def frame_count(step, result):
    if result == 0xFFFFFFFF:
        raise ZlgError(f"{step} 失败，返回值 0xFFFFFFFF")
    return result


class ReceivedFD(NamedTuple):
    can_id: int
    extended: bool
    brs: bool
    data: bytes
    timestamp: int
    is_data: bool = True

    def __str__(self):
        kind = "扩展" if self.extended else "标准"
        return (f"时间戳={self.timestamp}  CAN FD {kind}  ID=0x{self.can_id:X}  "
                f"BRS={int(self.brs)}  长度={len(self.data)}  {self.data.hex(' ').upper()}")


def board_description(info):
    return (f"{info.model.decode('ascii')} · SN {info.serial.decode('ascii')} · "
            f"固件 0x{info.firmware:04X} · 接口 0x{info.api:04X}")
