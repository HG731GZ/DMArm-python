"""DMArm 重力标定独立入口。选择 dmarm 解释器后直接运行本文件。"""

from math import radians
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt5 import QtWidgets

from dmarm import PROJECT_DIR
from dmarm.canfd.CanConfig import VELOCITY_CALIBRATION_FILE, create_joint_can_bus
from dmarm.control.Robot_UR import ArmModel, CAD_GRAVITY_GAIN
from GravityCalibration.dialog import GravityDialog
from GravityCalibration.sweep import SweepSettings
from GravityCalibration.worker import CalibrationWorker

MODEL_URDF = PROJECT_DIR / "ur_master_arm" / "ur_master_arm.urdf"  # 采集用的 CAD 重力模型
GRAVITY_GAIN = (*CAD_GRAVITY_GAIN[:5], 1.)  # 被测轴沿用原前馈倍率，J6 使用 CAD 值
USE_VELOCITY_CORRECTION = True  # 使用项目六轴反馈速度零偏和死区配置
CANFD_USE_TX_QUEUE = True  # CAN FD 周期使用队列发送
SWEEP = SweepSettings(
    pv_speed=radians(8), settle_time=0.5,  # PV 速度上限 8°/s，六轴连续停稳时间 0.5 s
    position_tolerance=radians(2), still_speed=radians(0.8),  # 采集邻域 ±2°，停稳速度 0.8°/s
    baseline_time=0.30, baseline_timeout=2.0,  # MIT 基准力矩下连续停稳窗口、最长等待时间，单位 s
    onset_time=0.04,  # 启动时连续同向速度确认时间，单位 s
    onset_travel=radians(0.10), speed_limit=radians(9),  # 启动位移 0.10°，被测轴超速保护 9°/s
    # 各轴相对带倍率重力基准允许叠加的关节侧力矩，单位 N·m。
    correction_bounds=((0, 0), (-4.5, 4.5), (-4.5, 4.5), (-0.8, 0.8), (-0.8, 0.8), (0, 0)),
)


def create_worker(*, velocity_correction=USE_VELOCITY_CORRECTION, queued_cycles=CANFD_USE_TX_QUEUE):
    bus = create_joint_can_bus(VELOCITY_CALIBRATION_FILE, velocity_correction)
    bus.device.log_frames = False
    return CalibrationWorker(bus, ArmModel.from_urdf(MODEL_URDF), GRAVITY_GAIN, SWEEP, queued_cycles)


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = GravityDialog(create_worker, MODEL_URDF)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
