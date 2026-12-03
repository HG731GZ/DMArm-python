"""双电机跟随的位置及误差曲线，数据来自 CAN 进程已收齐回包的控制批次。"""

import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
from PyQt5 import QtWidgets

from .session import Sample

SAMPLE_DTYPE = np.dtype([(name, "=f8") for name in Sample._fields])
DISPLAY_SECONDS = 5.0  # 跟随过程中显示最近 5 s 的曲线


class FollowPlot(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        fig = Figure(figsize=(7, 3.6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(fig)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.toolbar)
        self.angle, self.error = fig.subplots(2, 1, sharex=True, height_ratios=(2, 1))
        self.actual_line, = self.angle.plot([], [], color="#176a9d", label="0x02 实测")
        self.target_line, = self.angle.plot([], [], "--", color="#bd532b", label="0x02 目标")
        self.error_line, = self.error.plot([], [], color="#147b67")
        self.angle.legend(loc="upper right", ncols=2)
        self.angle.set_ylabel("位置 (°)")
        self.error.set_ylabel("目标 − 实测 (°)")
        self.error.set_xlabel("时间 (s)")
        for ax in (self.angle, self.error):
            ax.grid(alpha=.22)
            ax.ticklabel_format(axis="y", useOffset=False)

    def show_trace(self, samples, running):
        if running and len(samples):
            t = samples["elapsed_s"]
            samples = samples[t.searchsorted(t[-1] - DISPLAY_SECONDS):]
        # 和仍在追加的界面缓冲区解耦，缩放或重绘时只访问本次显示的数据。
        t = samples["elapsed_s"].copy()
        for line, name in ((self.actual_line, "follower_position_rad"), (self.target_line, "target_position_rad"),
                           (self.error_line, "error_rad")):
            line.set_data(t, np.degrees(samples[name]))
        for ax in (self.angle, self.error):
            ax.relim()
            ax.autoscale(enable=True)
        self.toolbar.setEnabled(not running)
        self.canvas.draw_idle()


def export_trace(path, buffer):
    values = np.frombuffer(buffer, dtype=np.float64).reshape(-1, len(Sample._fields))
    formats = ["%.9f"] * (len(Sample._fields) - 3) + ["%.0f"] * 3
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        np.savetxt(stream, values, fmt=formats, delimiter=",", header=",".join(Sample._fields), comments="")
