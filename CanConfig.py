"""主端和单电机调参程序共用的 CAN FD 通道配置。"""

from pathlib import Path

from CanProcess import CanProcessBus
from DMMotor import LIMITS, MOTOR_MODELS
from USBCANFD import USBCANFD

PROJECT_DIR = Path(__file__).resolve().parent
CANFD_DEVICE_INDEX = 0  # ZLG 设备索引，从 0 起
CANFD_CHANNEL_INDEX = 0  # CAN FD 通道索引，从 0 起
ZLG_SDK_DIR_WIN = PROJECT_DIR / "zlgcan_x64"  # 包含 DLL 和 kerneldlls 的厂商目录
ZLG_SDK_DIR_LINUX = PROJECT_DIR / "zlgcan_linux_x64"  # Linux x86_64 的厂商运行库目录
QUERY_TIMEOUT_S = 0.5  # 单条查询等待应答的时限，单位 s
CAN_CYCLE_DELAY_S = 0  # 本轮 CAN FD 反馈收齐后到下一轮的等待时间，单位 s；0 表示立即继续
CAN_COMMAND_MAX_AGE_S = 0.50  # 从控制所用六轴反馈起算的指令有效期，单位 s；超龄由 CAN 进程逐轴失能并回读
TOOL_UPDATE_CYCLES = 50  # 每隔多少轮 CAN FD 周期发送一次夹钳指令，取正整数；1 表示每轮都发
# 六关节 MIT 指令的软件力矩上限取各自协议 T_MAX 的 95%，单位 N·m。
MOTOR_OUTPUT_TORQUE_LIMIT_NM = tuple(0.95 * LIMITS[model][2] for model in MOTOR_MODELS[:6])


def create_raw_can_bus():
    device = USBCANFD(ZLG_SDK_DIR_WIN, ZLG_SDK_DIR_LINUX, CANFD_DEVICE_INDEX, CANFD_CHANNEL_INDEX,
                      QUERY_TIMEOUT_S, joint_torque_limits=MOTOR_OUTPUT_TORQUE_LIMIT_NM)
    return CanProcessBus(device, CAN_CYCLE_DELAY_S, TOOL_UPDATE_CYCLES, CAN_COMMAND_MAX_AGE_S)
