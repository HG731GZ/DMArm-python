"""双电机 MIT 跟随台架入口。在 PyCharm 选择 dmarm 解释器后直接运行。"""

from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmarm.canfd.CanConfig import create_raw_can_bus
from MITMotorFollow.session import FOLLOWER, LEADER, FollowSession, Settings

# 键为指令节点 ID，值为电机配置的反馈 CAN ID（Master ID），均为标准帧。
FEEDBACK_IDS = {LEADER: 0x11, FOLLOWER: 0x12}
INITIAL = Settings(kp=6.0, kd=0.60, use_leader_velocity=True)  # 0x02 起始 Kp（N·m/rad）与 Kd（N·m·s/rad）


def create_bus():
    # 两台台架电机独立回读量程，速度直接由本机反馈码换算。
    bus = create_raw_can_bus(FollowSession)
    bus.device.feedback_ids = FEEDBACK_IDS.copy()
    bus.device.log_frames = False
    return bus


def main():
    from PyQt5 import QtWidgets
    from MITMotorFollow.dialog import FollowWindow

    app = QtWidgets.QApplication(sys.argv)
    window = FollowWindow(create_bus(), INITIAL)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
