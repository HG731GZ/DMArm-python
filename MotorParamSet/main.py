"""单电机调参独立入口。选择 dmarm 解释器后直接运行本文件。"""

from pathlib import Path
import sys

# 直接运行此文件时，将项目根目录加入搜索路径以加载共用驱动。
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PyQt5 import QtWidgets

from dmarm.canfd.CanConfig import POSITION_VELOCITY_PROFILES, create_raw_can_bus
from MotorParamSet.dialog import MotorParamDialog
from MotorParamSet.motion import MotorCommandSession


def main():
    app = QtWidgets.QApplication(sys.argv)
    try:
        bus = create_raw_can_bus(MotorCommandSession, velocity_profiles=POSITION_VELOCITY_PROFILES)
    except (OSError, ValueError) as error:
        QtWidgets.QMessageBox.critical(None, "调参通道配置错误", str(error))
        return 1
    window = MotorParamDialog(None, bus)
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
