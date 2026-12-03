"""DMArm 六轴 MIT 位置调参独立入口。在 PyCharm 选择 dmarm 解释器后可直接运行。"""

from math import radians
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmarm import PROJECT_DIR
from dmarm.canfd.CanConfig import VELOCITY_CALIBRATION_FILE, create_joint_can_bus
from dmarm.control.Robot_UR import ArmModel, CAD_GRAVITY_GAIN
from MITPositionTuning.worker import ApproachSettings, TuningWorker

GAINS_FILE = PROJECT_DIR / "config" / "mit_position_gains.json"  # 六轴电机 Kp、Kd，单位 N·m/rad、N·m·s/rad
MODEL_URDF = PROJECT_DIR / "ur_master_arm" / "ur_master_arm.urdf"  # 主端 CAD 重力模型
GRAVITY_GAIN = CAD_GRAVITY_GAIN  # 与主程序共用的 J1～J6 电机侧重力前馈倍率
CANFD_USE_TX_QUEUE = True  # 六轴使用 CAN FD 队列发送
APPROACH = ApproachSettings(
    speed=radians(8),  # 移至起点的单轴峰值速度、阶跃时 PV 持位的速度上限，8 °/s
    tolerance=radians(2), still_speed=radians(2),  # 允许确认起点的位置误差 2°、速度 2 °/s
    dwell=0.3, settle_timeout=8.0,  # 连续停稳时间、规划到达后允许的最长等待时间，单位 s
)


def create_worker():
    bus = create_joint_can_bus(VELOCITY_CALIBRATION_FILE, True)
    bus.device.log_frames = False
    return TuningWorker(bus, ArmModel.from_urdf(MODEL_URDF), GRAVITY_GAIN, APPROACH, CANFD_USE_TX_QUEUE)


def main():
    # Windows 子进程只负责 CAN FD，在界面进程中加载绘图库。
    from PyQt5 import QtWidgets
    from MITPositionTuning.dialog import TuningWindow

    app = QtWidgets.QApplication(sys.argv)
    try:
        window = TuningWindow(create_worker, GAINS_FILE)
    except (ValueError, OSError) as error:
        QtWidgets.QMessageBox.critical(None, "MIT 调参工具启动失败", str(error))
        return 1
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
