"""独立调参窗口的设备操作、日志选择与结果显示。"""

from datetime import datetime
from math import degrees, radians
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from dmarm import PROJECT_DIR
from dmarm.canfd.CanWorker import JOINTS
from dmarm.control.Robot_UR import Robot_UR
from .experiment import Gains, Trajectory
from .ui_TuningWindow import Ui_TuningWindow
from .worker import Phase


class TuningWindow(QtWidgets.QMainWindow):
    def __init__(self, create_worker, gains_file):
        super().__init__()
        self.ui = ui = Ui_TuningWindow()
        ui.setupUi(self)
        self.create_worker = create_worker
        self.gains_file = gains_file
        self.worker = self.trajectory = self.log_path = self.result = None
        self.close_after_release = False
        self.kp_boxes = [getattr(ui, f"kp{n}") for n in JOINTS]
        self.kd_boxes = [getattr(ui, f"kd{n}") for n in JOINTS]
        self.pose_labels = [getattr(ui, f"pose{n}") for n in JOINTS]
        gains = Gains.load(gains_file)
        for boxes, values in ((self.kp_boxes, gains.kp), (self.kd_boxes, gains.kd)):
            for box, value in zip(boxes, values):
                box.setValue(value)
        ui.canButton.clicked.connect(self.toggle_can)
        ui.enableButton.clicked.connect(lambda: self.command("enable"))
        ui.disableButton.clicked.connect(lambda: self.command("disable_all"))
        ui.releaseButton.clicked.connect(lambda: self.command("stop"))
        ui.saveGainsButton.clicked.connect(self.save_gains)
        ui.stepButton.clicked.connect(self.step)
        ui.loadButton.clicked.connect(self.choose_log)
        ui.sourceBox.currentIndexChanged.connect(self.load_trajectory)
        ui.approachButton.clicked.connect(self.prepare)
        ui.playButton.clicked.connect(lambda: self.command("play"))
        ui.exportButton.clicked.connect(self.export)
        self.timer = QtCore.QTimer(self, interval=75)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.refresh()

    def gains(self):
        return Gains(tuple(b.value() for b in self.kp_boxes), tuple(b.value() for b in self.kd_boxes))

    def save_gains(self):
        try:
            self.gains().save(self.gains_file)
            self.ui.messages.appendPlainText(f"六轴增益已保存至 {self.gains_file}")
        except OSError as error:
            self.ui.messages.appendPlainText(f"保存增益失败：{error}")

    def toggle_can(self):
        if self.worker is None:
            try:
                self.worker = self.create_worker()
            except (OSError, ValueError, RuntimeError) as error:
                self.ui.messages.appendPlainText(f"设备或模型初始化失败：{error}")
                return
            self.worker.start()
        else:
            self.command("close")
        self.refresh()

    def command(self, action, args=()):
        if self.worker is not None:
            if not self.worker.submit(action, args):
                self.ui.messages.appendPlainText("设备正在处理上一项操作")
            self.refresh()

    def step(self):
        ui = self.ui
        self.command("step", (ui.stepAxis.currentIndex() + 1, radians(ui.deltaBox.value()),
                              ui.durationBox.value(), self.gains()))

    def choose_log(self):
        name, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "选择遥操作 CSV", str(self.log_path or (PROJECT_DIR / "logs")), "遥操作日志 (*.csv)")
        if name:
            self.log_path = Path(name)
            self.load_trajectory()

    def load_trajectory(self):
        if self.log_path is None:
            return
        ui = self.ui
        self.trajectory = None
        try:
            trace = Trajectory.load(self.log_path, ("master", "slave")[ui.sourceBox.currentIndex()])
        except (OSError, ValueError) as error:
            ui.fileLabel.setText(f"{self.log_path.name} · 载入失败")
            ui.messages.appendPlainText(str(error))
        else:
            self.trajectory = trace
            ui.fileLabel.setText(f"{trace.name} · {len(trace.time):,} 点 · {trace.time[-1]:.2f} s")
        ui.fileLabel.setToolTip(str(self.log_path))
        self.refresh()

    def prepare(self):
        self.command("prepare", (self.trajectory, self.ui.rateBox.value(), self.gains()))

    def show_result(self, trial):
        self.result = trial
        text = trial.title
        if trial.step_axis is not None:
            overshoot, bias = trial.step_metrics()
            text += f"    超调 {overshoot:.1f}%    稳态误差估计 {bias:+.3f}°（末 20% 时间窗）"
        self.ui.resultLabel.setText(text)
        self.ui.plot.show_trial(trial)
        self.ui.tabs.setTabEnabled(self.ui.tabs.indexOf(self.ui.resultTab), True)
        self.ui.tabs.setCurrentWidget(self.ui.resultTab)

    def export(self):
        filename = f"mit_position_{datetime.now():%Y%m%d_%H%M%S}.csv"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "导出本次调参数据", str(PROJECT_DIR / "logs" / filename), "CSV 数据 (*.csv)")
        if name:
            try:
                self.result.export(Path(name))
                self.ui.messages.appendPlainText(f"本次调参数据已导出至 {name}")
            except OSError as error:
                self.ui.messages.appendPlainText(f"数据导出失败：{error}")

    def refresh(self):
        state = None
        phase = Phase.DRAG
        if self.worker is not None:
            running = self.worker.is_alive()
            state, messages, phase, result = self.worker.tuning_snapshot()
            if messages:
                self.ui.messages.appendPlainText("\n".join(messages))
            rate = f"   ·   CAN FD {state.hz:.0f} Hz" if state.streaming else ""
            self.ui.statusLabel.setText(state.message + rate)
            if result is not None and result is not self.result:
                self.show_result(result)
            if not running:
                self.worker = state = None
                if self.close_after_release:
                    self.close()
                    return
        self.update_controls(state, phase)

    def update_controls(self, state, phase):
        ui = self.ui
        idle = state is None or not state.busy
        editable = idle and phase is Phase.DRAG
        dragging = bool(state and state.can_tune and state.gravity and editable)
        ui.canButton.setText("关闭 CAN FD" if self.worker else "打开 CAN FD")
        ui.canButton.setEnabled(self.worker is None or self.worker.can_close())
        ui.enableButton.setEnabled(bool(state and idle and self.worker.can_enable(state)))
        ui.disableButton.setEnabled(bool(state and state.opened))
        ui.releaseButton.setEnabled(bool(state and state.streaming and (state.busy or phase is not Phase.DRAG)))
        for widget in (*self.kp_boxes, *self.kd_boxes, ui.saveGainsButton):
            widget.setEnabled(editable)
        ui.stepGroup.setEnabled(editable)
        ui.stepButton.setEnabled(dragging)
        for widget in (ui.sourceBox, ui.loadButton, ui.rateBox):
            widget.setEnabled(editable)
        ui.approachButton.setEnabled(dragging and self.trajectory is not None)
        ui.playButton.setEnabled(bool(state and state.can_tune and idle and phase is Phase.READY))
        ui.tabs.setTabEnabled(ui.tabs.indexOf(ui.resultTab), self.result is not None and editable)
        ui.exportButton.setEnabled(self.result is not None and editable)
        for i, label in enumerate(self.pose_labels):
            fb = state.motors[i][1] if state else None
            label.setText(f"{degrees(fb.position / Robot_UR.ratio[i]):+.2f}" if fb else "—")

    def closeEvent(self, event):
        if self.worker is None:
            super().closeEvent(event)
            return
        event.ignore()
        if self.worker.submit("close"):
            self.close_after_release = True
        else:
            if self.worker.state.streaming:
                self.worker.submit("stop")
            self.ui.messages.appendPlainText("请支撑机械臂并执行六轴失能，回读确认后可关闭窗口。")
