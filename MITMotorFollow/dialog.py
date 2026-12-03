"""双电机跟随的 Qt 操作窗口。界面低频取回数据和提交参数。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from math import degrees
from pathlib import Path
from time import perf_counter

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from dmarm import PROJECT_DIR
from dmarm.canfd.CanProcess import CanProcessLost
from dmarm.canfd.DMMotor import STATUS_NAMES
from dmarm.canfd.USBCANFD import OperationInterrupted
from dmarm.canfd.zlgcan import ZlgError
from .plot import SAMPLE_DTYPE, export_trace
from .session import CONTROL_HZ, NODES, Settings
from .ui_FollowWindow import Ui_FollowWindow


class FollowWindow(QtWidgets.QMainWindow):
    replied = QtCore.pyqtSignal(str, object, bool, str)

    def __init__(self, bus, initial):
        super().__init__()
        self.ui = ui = Ui_FollowWindow()
        ui.setupUi(self)
        self.bus = bus
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="双电机管理")
        self.view = self.inflight = self.pending = None
        self.connected = self.exit_requested = False
        self.capture_id = 0
        self.history = bytearray()
        self.drawn_at = 0.
        self.log_directory = None
        ui.kpBox.setValue(initial.kp)
        ui.kdBox.setValue(initial.kd)
        ui.velocityBox.setCurrentIndex(0 if initial.use_leader_velocity else 1)
        self.replied.connect(self.finish)
        ui.connectButton.clicked.connect(lambda: self.submit("close" if self.connected else "open"))
        ui.startButton.clicked.connect(lambda: self.submit("start", (self.settings(), ui.referenceBox.currentIndex() == 0)))
        ui.applyButton.clicked.connect(lambda: self.submit("apply", (self.settings(),)))
        ui.stopButton.clicked.connect(lambda: self.submit("stop"))
        ui.saveButton.clicked.connect(self.save)
        ui.openLogButton.clicked.connect(self.open_log_directory)
        ui.kpBox.valueChanged.connect(self.update_controls)
        ui.kdBox.valueChanged.connect(self.update_controls)
        ui.velocityBox.currentIndexChanged.connect(self.update_controls)
        self.timer = QtCore.QTimer(self, interval=50)
        self.timer.timeout.connect(self.poll)
        self.timer.start()
        self.update_controls()

    def settings(self):
        return Settings(self.ui.kpBox.value(), self.ui.kdBox.value(), self.ui.velocityBox.currentIndex() == 0)

    def submit(self, op, args=()):
        if op in ("stop", "close"):
            if self.inflight == op or (self.pending and self.pending[0] == "close"):
                return
            self.bus.interrupt()
        self.pending = op, args, self.bus.epoch.value
        self.pump()

    def pump(self):
        if self.pending and self.inflight is None:
            op, args, generation = self.pending
            self.pending = None
            self.inflight = op
            self.executor.submit(self.execute, op, args, generation)
        self.update_controls()

    def poll(self):
        if self.connected and self.view and self.view.running and self.inflight is None and not self.pending:
            self.submit("state")

    def execute(self, op, args, generation):
        bus = self.bus
        bus.generation = generation
        view, error = None, ""
        try:
            if op == "open":
                bus.open(listen_only=False)
                try:
                    view = bus.request("pair_read")
                except (ZlgError, OSError, OperationInterrupted, CanProcessLost):
                    bus.close()
                    raise
            elif op == "close":
                view = bus.request("pair_release")
                if not view.owned:
                    bus.close()
            else:
                view = bus.request("pair_" + op, args)
        except OperationInterrupted:
            error = "操作已中止"
        except (CanProcessLost, ZlgError, OSError, ValueError) as exc:
            error = str(exc)
        self.replied.emit(op, view, bus.started, error)

    def finish(self, op, view, connected, error):
        self.inflight = None
        was_connected = self.connected
        self.connected = connected
        if op == "open":
            self.capture_id = 0
        if view is not None:
            self.show_view(view)
        if not connected:
            if self.view is not None and self.view.running:
                self.ui.plot.show_trace(np.frombuffer(self.history, dtype=SAMPLE_DTYPE), False)
                error += "。两轴失能状态须现场确认"
                # 收发进程已退出，界面仍可在本轮文件中追加自己观测到的断连时刻。
                try:
                    with (self.log_directory / "events.log").open("a", encoding="utf-8") as stream:
                        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                        stream.write(f"{stamp}  [界面检测到连接中断] {error}\n")
                except OSError as exc:
                    self.ui.logLabel.setText(f"无法追加断连记录　{self.log_directory}　{exc}")
            self.view = None
            self.pending = None
            if op == "close" and not error:
                self.ui.statusLabel.setText("CAN FD 连接已关闭")
            if self.exit_requested:
                if was_connected and error:
                    self.exit_requested = False
                else:
                    self.close()
                    return
        elif op == "close":
            # 失能未确认时保留通道，操作者可检查设备后再次执行失能。
            self.exit_requested = False
        if error:
            self.ui.statusLabel.setText(error)
        self.pump()

    def show_view(self, view):
        was_running = self.view is not None and self.view.running
        self.view = view
        new_run = view.run_id and view.run_id != self.capture_id
        if new_run:
            self.history.clear()
            self.capture_id = view.run_id
            self.drawn_at = 0.
        self.history.extend(view.samples)
        ui = self.ui
        ui.statusLabel.setText(view.message)
        if view.log_directory or view.log_error:
            self.log_directory = Path(view.log_directory) if view.log_directory else None
            name = self.log_directory.relative_to(PROJECT_DIR) if self.log_directory else ""
            ui.logLabel.setText(f"本次自动日志　{name}" if not view.log_error else f"自动日志异常　{name}　{view.log_error}")
            ui.openLogButton.setEnabled(self.log_directory is not None)
        if view.limits:
            limits = [f"0x{n:02X} {STATUS_NAMES.get(status, '未知')}　±{p:g} rad / ±{v:g} rad/s / ±{t:g} N·m"
                      for n, status, (p, v, t) in zip(NODES, view.statuses, view.limits)]
            ui.limitsLabel.setText("　　".join(limits))
        freq = f"{view.hz:.1f} Hz" if view.hz else "—"
        ui.rateLabel.setText(f"目标 {CONTROL_HZ} Hz　实测 {freq}　漏拍 {view.missed}　最大间隔 {view.max_interval_ms:.2f} ms")
        if view.run_id and self.history:
            samples = np.frombuffer(self.history, dtype=SAMPLE_DTYPE)
            last = samples[-1]
            ui.motorLabel.setText(f"0x01 采样角 {degrees(last['leader_position_rad']):+.3f}°　　"
                                  f"0x02 目标 {degrees(last['target_position_rad']):+.3f}°　　"
                                  f"0x02 实测 {degrees(last['follower_position_rad']):+.3f}°")
            ui.errorLabel.setText(f"误差 {degrees(last['error_rad']):+.3f}°　"
                                  f"PD 估算 {last['estimated_pd_nm']:+.3f} N·m　反馈力矩 {last['follower_torque_nm']:+.3f} N·m")
            now = perf_counter()
            if new_run or (view.running and now - self.drawn_at >= .15) or (was_running and not view.running):
                ui.plot.show_trace(samples, view.running)
                self.drawn_at = now
        elif new_run:
            ui.motorLabel.setText("本轮未取得双轴控制采样")
            ui.errorLabel.clear()
            ui.plot.show_trace(np.frombuffer(self.history, dtype=SAMPLE_DTYPE), False)

    def update_controls(self):
        ui = self.ui
        running = bool(self.connected and self.view and self.view.running)
        idle = self.inflight in (None, "state") and not self.pending and not self.exit_requested
        ready = bool(self.connected and self.view and not self.view.owned and self.view.statuses == (0, 0))
        ui.connectButton.setText("关闭连接" if self.connected else "连接并读取两台电机")
        ui.connectButton.setEnabled(idle)
        ui.startButton.setEnabled(idle and ready and not running)
        ui.stopButton.setEnabled(self.connected and self.inflight not in ("stop", "close") and not self.exit_requested)
        ui.referenceBox.setEnabled(idle and not running)
        ui.applyButton.setEnabled(bool(idle and running and self.settings() != self.view.settings))
        ui.saveButton.setEnabled(bool(self.history) and not running and idle)

    def save(self):
        filename = f"mit_follow_{datetime.now():%Y%m%d_%H%M%S}.csv"
        name, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "导出双电机逐拍数据", str(PROJECT_DIR / "logs" / filename), "CSV 数据 (*.csv)")
        if name:
            try:
                export_trace(Path(name), self.history)
                self.ui.statusLabel.setText(f"已导出 {name}")
            except OSError as error:
                self.ui.statusLabel.setText(f"导出失败：{error}")

    def open_log_directory(self):
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.log_directory))):
            self.ui.statusLabel.setText(f"请在资源管理器中打开 {self.log_directory}")

    def closeEvent(self, event):
        if not self.connected and self.inflight is None:
            self.timer.stop()
            self.executor.shutdown(wait=True)
            super().closeEvent(event)
            return
        event.ignore()
        self.exit_requested = True
        self.submit("close")
