"""用当前解释器的 pyuic5 生成项目的 Qt 界面。"""

import os
from pathlib import Path
import subprocess
import sys


def generate():
    project_dir = Path(__file__).resolve().parents[1]
    ui_dir = project_dir / "dmarm" / "ui"
    for ui in (
        ui_dir / "Form1.ui", ui_dir / "ZeroDialog.ui", ui_dir / "FrictionDialog.ui",
        project_dir / "GravityCalibration" / "GravityDialog.ui", project_dir / "MotorParamSet" / "MotorParamDialog.ui",
        project_dir / "MITPositionTuning" / "TuningWindow.ui",
        project_dir / "MITMotorFollow" / "FollowWindow.ui",
    ):
        name = ui.stem
        source = subprocess.check_output(
            [sys.executable, "-m", "PyQt5.uic.pyuic", f"{name}.ui"],
            cwd=ui.parent, encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        header = f"# 本文件由 {name}.ui 自动生成，修改界面后请在项目根目录运行 python tools/generate_ui.py。\n\n"
        ui.with_name(f"ui_{name}.py").write_text(
            header + source[source.index("from PyQt5 import"):], encoding="utf-8"
        )


if __name__ == "__main__":
    generate()
