"""在 Qt 窗口内比较每批 MIT 位置目标和对应的六轴反馈。"""

import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
import numpy as np
from PyQt5 import QtWidgets


class ResponsePlot(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "DejaVu Sans"]
        self.figure = Figure(layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(self.toolbar)

    def show_trial(self, trial):
        data = trial.data
        t = data[:, 0]
        target, measured = np.degrees(data[:, 1:7]), np.degrees(data[:, 7:13])
        error = target - measured
        rms = np.sqrt(np.mean(error ** 2, axis=0))
        peak = np.max(np.abs(error), axis=0)
        self.figure.clear()
        axes = self.figure.subplots(3, 2, sharex=True)
        for i, ax in enumerate(axes.flat):
            feedback, = ax.plot(t, measured[:, i], color="#176a9d", linewidth=1.4)
            reference, = ax.plot(t, target[:, i], color="#bd532b", linestyle="--", linewidth=1.1,
                                 drawstyle="steps-pre" if trial.step_axis else "default")
            setting = f"Kp {trial.gains.kp[i]:g}   Kd {trial.gains.kd[i]:g}" if trial.uses_mit(i + 1) else "PV 持位"
            ax.set_title(f"J{i + 1}    {setting}", loc="left", fontsize=9)
            ax.set_title(f"RMSE {rms[i]:.2f}°   峰值误差 {peak[i]:.2f}°", loc="right", fontsize=8)
            ax.ticklabel_format(axis="y", useOffset=False)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=.22)
            ax.margins(x=.02 if trial.step_axis else 0)
        self.figure.legend((reference, feedback), ("目标", "实测"), loc="outside upper center",
                           ncols=2, frameon=False, fontsize=9)
        self.figure.supxlabel("时间 (s)", fontsize=10)
        self.figure.supylabel("DH 关节角 (°)", fontsize=10)
        self.toolbar.update()
        self.canvas.draw_idle()
