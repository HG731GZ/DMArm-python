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
GRAVITY_GAIN = CAD_GRAVITY_GAIN  # 原模型在 MIT 采集时使用的 J1～J6 前馈倍率，无单位
USE_VELOCITY_CORRECTION = True  # 使用项目六轴反馈速度零偏和死区配置
CANFD_USE_TX_QUEUE = True  # CAN FD 周期使用队列发送
SWEEP = SweepSettings(
    pv_speed=radians(8), settle_time=0.5,  # PV 速度上限 8°/s，六轴连续停稳时间 0.5 s
    position_tolerance=radians(0.4), still_speed=radians(0.8),  # PV 到位角差 0.4°，停稳速度 0.8°/s
    ramp_time=0.4,  # 往返加减速时间，单位 s
    kp=(0, 45, 45, 14, 14, 12),  # 各轴跟踪刚度，单位 N·m/rad
    ki=(0, 18, 18, 7, 7, 5),  # 各轴跟踪积分增益，单位 N·m/(rad·s)
    kd=(0, 3, 3, 0.9, 0.9, 0.7),  # 各轴跟踪阻尼，单位 N·m·s/rad
    correction_limit=(0, 2.5, 2.5, 0.8, 0.8, 0.6),  # 各轴重力前馈外的附加力矩上限，单位 N·m
)


def create_worker():
    bus = create_joint_can_bus(VELOCITY_CALIBRATION_FILE, USE_VELOCITY_CORRECTION)
    bus.device.log_frames = False
    return CalibrationWorker(bus, ArmModel.from_urdf(MODEL_URDF), GRAVITY_GAIN, SWEEP, CANFD_USE_TX_QUEUE)


def main():
    app = QtWidgets.QApplication(sys.argv)
    window = GravityDialog(create_worker, MODEL_URDF)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
