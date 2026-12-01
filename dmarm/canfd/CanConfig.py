"""主端和独立工具共用的 CAN FD 通道配置。"""

from dmarm import PROJECT_DIR
from .CanProcess import CanProcessBus, CanSession
from .DMMotor import LIMITS, MOTOR_MODELS, MotorVelocityCorrection
from .PositionVelocity import PositionVelocityFilter, VelocityFilterParameters
from .USBCANFD import USBCANFD

CANFD_DEVICE_INDEX = 0  # ZLG 设备索引，从 0 起
CANFD_CHANNEL_INDEX = 0  # CAN FD 通道索引，从 0 起
ZLG_SDK_DIR = PROJECT_DIR / "vendor" / "zlgcan_x64"  # 包含 Windows x64 DLL 和 kerneldlls 的厂商目录
QUERY_TIMEOUT_S = 0.5  # 单条查询等待应答的时限，单位 s
CAN_CYCLE_DELAY_S = 0  # 本轮 CAN FD 反馈收齐后到下一轮的等待时间，单位 s；0 表示立即继续
CAN_COMMAND_MAX_AGE_S = 0.50  # 从控制所用六轴反馈起算的指令有效期，单位 s；超龄由 CAN 进程逐轴失能并回读
TOOL_UPDATE_CYCLES = 50  # 每隔多少轮 CAN FD 周期发送一次夹钳指令，取正整数；1 表示每轮都发
# 六关节 MIT 指令的软件力矩上限取各自协议 T_MAX 的 95%，单位 N·m。
MOTOR_OUTPUT_TORQUE_LIMIT_NM = tuple(0.95 * LIMITS[model][2] for model in MOTOR_MODELS[:6])
# 各型号依次为白加速度谱密度与位置测量方差之比（s⁻³）、开始和完成交接的 Vmax 比例。
# 12 月 1 日六轴位置码日志定参。3507 仅有低速夹钳样本，交接比例暂用 50%～70%。
POSITION_VELOCITY_PROFILES = {
    4340: VelocityFilterParameters(6.3e5, 0.50, 0.70),
    4310: VelocityFilterParameters(3.2e6, 0.60, 0.80),
    3507: VelocityFilterParameters(5.0e5, 0.50, 0.70),
}
VELOCITY_CALIBRATION_FILE = PROJECT_DIR / "config" / "velocity_calibration.json"


def create_raw_can_bus(session_type=CanSession, *, velocity_profiles=None):
    device = USBCANFD(ZLG_SDK_DIR, CANFD_DEVICE_INDEX, CANFD_CHANNEL_INDEX,
                      QUERY_TIMEOUT_S, joint_torque_limits=MOTOR_OUTPUT_TORQUE_LIMIT_NM)
    if velocity_profiles is not None:
        for motor, model in zip(device.motors.values(), MOTOR_MODELS):
            motor.velocity_filter = PositionVelocityFilter(velocity_profiles[model])
    return CanProcessBus(device, CAN_CYCLE_DELAY_S, TOOL_UPDATE_CYCLES, CAN_COMMAND_MAX_AGE_S, session_type)


def create_joint_can_bus(calibration_path, apply_correction, *, raw_velocity=False):
    """为六关节控制加载同一套估速参数和实机速度零偏。"""
    bus = create_raw_can_bus(velocity_profiles=None if raw_velocity else POSITION_VELOCITY_PROFILES)
    if not raw_velocity and (apply_correction or calibration_path.exists()):
        joints = range(1, 7)
        corrections = MotorVelocityCorrection.load_axes(calibration_path, joints)
        for node, correction in zip(joints, corrections):
            bus.motors[node].velocity_correction = correction
            bus.motors[node].apply_velocity_correction = apply_correction
    return bus
