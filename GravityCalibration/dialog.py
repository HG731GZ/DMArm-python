"""重力标定的姿态、采集状态和离线模型导出入口。"""

from datetime import datetime
from math import degrees, radians
from pathlib import Path
import sys
from threading import Event

import numpy as np
from PyQt5 import QtCore, QtWidgets

from dmarm import PROJECT_DIR
from dmarm.control.Robot_UR import ArmModel, CAD_GRAVITY_GAIN, Robot_UR
from .history import find_session, new_session, pose_history, timestamp
from .poses import CalibrationPose, DEFAULT_POSE_FILE, MEASURE_AXES, ROLE_NAMES, read_poses
from .sweep import PARAMETER_UNITS, ScanStopped, SweepPlan, SweepSettings, save_scan
from .ui_GravityDialog import Ui_GravityDialog


class GravityDialog(QtWidgets.QDialog):
    axis_completed = QtCore.pyqtSignal(object, int, int, str, object)

    def __init__(self, create_worker, model_urdf):
        super().__init__()
        self.ui = ui = Ui_GravityDialog()
        ui.setupUi(self)
        self.preview_model = ArmModel.from_urdf(model_urdf)
        self.preview_data = self.preview_model.model.createData()
        ui.armView.set_model(model_urdf, self.preview_model.assembly, 1.0)
        self.empty_preview_text = ui.previewLabel.text()
        self.idle_text = ui.statusLabel.text()
        self.create_worker = create_worker
        self.worker = None
        self.close_after_release = False
        self.state = self.cancelled = None
        self.file_directory = self.manual_directory = None
        self.completed = set()
        self.root = PROJECT_DIR / "logs" / "gravity_calibration" / "breakaway"
        self.process = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.setProcessChannelMode(QtCore.QProcess.MergedChannels)
        self.process.stateChanged.connect(lambda _: self.update_state(self.state))
        self.process.finished.connect(self.fit_finished)
        self.process.errorOccurred.connect(self.fit_error)
        self.axis_completed.connect(self.axis_saved, QtCore.Qt.QueuedConnection)
        ui.canButton.clicked.connect(self.toggle_can)
        ui.enableButton.clicked.connect(lambda: self.worker.submit("enable", (radians(ui.pv_speedBox.value()),)))
        ui.disableButton.clicked.connect(lambda: self.worker.submit("disable_all"))
        ui.readPoseButton.clicked.connect(self.read_pose)
        ui.loadPosesButton.clicked.connect(self.choose_pose_file)
        ui.poseTable.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        ui.poseTable.horizontalHeader().setSectionResizeMode(7, QtWidgets.QHeaderView.ResizeToContents)
        ui.poseTable.selectionModel().currentRowChanged.connect(
            lambda current, _: self.preview_pose(current.row()))
        ui.prevPoseButton.clicked.connect(lambda: ui.poseTable.selectRow(ui.poseTable.currentRow() - 1))
        ui.nextPoseButton.clicked.connect(lambda: ui.poseTable.selectRow(ui.poseTable.currentRow() + 1))
        ui.poseTabs.currentChanged.connect(lambda _: self.update_state(self.state))
        ui.scopeBox.currentIndexChanged.connect(lambda _: self.update_state(self.state))
        ui.startButton.clicked.connect(self.start)
        ui.cancelButton.clicked.connect(self.cancel)
        ui.fitButton.clicked.connect(self.fit)
        self.timer = QtCore.QTimer(self, interval=75)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.load_pose_file(DEFAULT_POSE_FILE)

    @property
    def directory(self):
        return self.file_directory if self.ui.poseTabs.currentWidget() is self.ui.fileTab else self.manual_directory

    def append_status(self, message):
        log = self.ui.results
        log.appendPlainText(message)
        if self.directory is not None:
            try:
                with (self.directory / "calibration.log").open("a", encoding="utf-8") as stream:
                    stream.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}\n")
            except OSError as error:
                log.appendPlainText(f"状态日志写入失败：{error}")
        scroll = log.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def toggle_can(self):
        if self.worker is not None:
            self.worker.submit("close")
            return
        try:
            self.worker = self.create_worker(velocity_correction=self.ui.velocityCorrection.isChecked(),
                                             queued_cycles=self.ui.txQueue.isChecked())
        except (ValueError, OSError, RuntimeError) as error:
            self.append_status(f"无法初始化标定设备或模型：{error}")
            return
        self.worker.start()
        self.refresh()

    def refresh(self):
        if self.worker is None:
            return
        running = self.worker.is_alive()
        state, messages = self.worker.snapshot()
        if messages:
            self.append_status("\n".join(messages))
        if running:
            self.update_state(state)
            return
        self.worker = None
        self.update_state(None)
        if self.close_after_release:
            self.close_after_release = False
            self.reject()

    def read_pose(self):
        feedback = [fb for _, fb in self.state.motors[:6]]
        angles = [degrees(fb.position / ratio) for fb, ratio in zip(feedback, Robot_UR.ratio)]
        self.ui.poseEdit.setText("  ".join(f"{a:.3f}" for a in angles))

    def choose_pose_file(self):
        name, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择重力标定姿态", str(self.pose_file),
                                                       "姿态文件 (*.json)")
        if name:
            self.load_pose_file(Path(name))

    def load_pose_file(self, path):
        self.pose_file = path
        ui = self.ui
        self.file_directory = None
        self.completed.clear()
        try:
            self.file_poses = read_poses(path)
            self.file_directory = find_session(self.root, self.file_poses)
            fits = sum(pose.role == "fit" for pose in self.file_poses)
            ui.fileLabel.setText(f"{path.name}　拟合 {fits}，留出 {len(self.file_poses) - fits}")
        except (OSError, ValueError) as error:
            self.file_poses = ()
            ui.fileLabel.setText(f"{path.name}　加载失败")
            self.append_status(f"无法读取姿态文件 {path}：{error}")
        ui.fileLabel.setToolTip(str(path))
        with QtCore.QSignalBlocker(ui.poseTable.selectionModel()):
            ui.poseTable.setRowCount(len(self.file_poses))
            for row, pose in enumerate(self.file_poses):
                values = (ROLE_NAMES[pose.role], *(f"{a:g}" for a in pose.dh_deg))
                for column, value in enumerate(values):
                    ui.poseTable.setItem(row, column, QtWidgets.QTableWidgetItem(value))
                self.update_pose_status(row + 1)
            if self.file_poses:
                ui.poseTable.selectRow(0)
        self.preview_pose(ui.poseTable.currentRow())
        self.update_state(self.state)

    def preview_pose(self, row):
        ui = self.ui
        total = len(self.file_poses)
        ui.prevPoseButton.setEnabled(row > 0)
        ui.nextPoseButton.setEnabled(0 <= row < total - 1)
        ui.armView.setVisible(row >= 0)
        if row < 0:
            ui.armView.master = None
            ui.previewLabel.setText(self.empty_preview_text)
            return
        pose = self.file_poses[row]
        ui.armView.master = self.preview_model.pose(np.deg2rad(pose.dh_deg), np.zeros(6), self.preview_data)
        ui.armView.update()
        ui.previewLabel.setText(f"{row + 1} / {total}　{ROLE_NAMES[pose.role]}")

    def update_pose_status(self, number):
        role = self.file_poses[number - 1].role
        files, count = pose_history(self.file_directory, number, role) if self.file_directory else ([], 0)
        if files:
            self.completed.add(number)
            text = "已采集"
            if count < len(MEASURE_AXES):
                text += f"（重采 {count}/{len(MEASURE_AXES)}）"
        else:
            self.completed.discard(number)
            text = f"已采 {count}/{len(MEASURE_AXES)}" if count else "未采集"
        item = QtWidgets.QTableWidgetItem(text)
        item.setToolTip(text)
        self.ui.poseTable.setItem(number - 1, 7, item)

    def file_numbers(self):
        numbers = range(1, len(self.file_poses) + 1)
        scope = self.ui.scopeBox.currentIndex()
        if scope == 0:
            row = self.ui.poseTable.currentRow()
            return (row + 1,) if row >= 0 else ()
        if scope == 1:
            return tuple(n for n in numbers if n not in self.completed)
        return numbers

    def sweep_plans(self):
        ui = self.ui
        if ui.poseTabs.currentWidget() is ui.fileTab:
            poses = [(n, self.file_poses[n - 1]) for n in self.file_numbers()]
            axes = tuple(n for n in MEASURE_AXES if getattr(ui, f"fileAxis{n}").isChecked())
        else:
            angles = tuple(float(v) for v in ui.poseEdit.text().replace(",", " ").split())
            poses = [(1, CalibrationPose(("fit", "validation")[ui.roleBox.currentIndex()], angles))]
            axes = tuple(n for n in MEASURE_AXES if getattr(ui, f"axis{n}").isChecked())
        return tuple((number, SweepPlan(tuple(map(radians, pose.dh_deg)), axes, ui.rateBox.value(),
                                        radians(ui.onsetSpeedBox.value()), radians(ui.deviationBox.value()), pose.role))
                     for number, pose in poses)

    def capture_parameters(self):
        ui = self.ui
        values = {}
        for name, unit in PARAMETER_UNITS.items():
            value = getattr(ui, name + "Box").value()
            values[name] = radians(value) if unit.startswith("°") else value
        bounds = tuple((getattr(ui, f"lower{n}Box").value(), getattr(ui, f"upper{n}Box").value())
                       for n in MEASURE_AXES)
        gains = (CAD_GRAVITY_GAIN[0], *(getattr(ui, f"gain{n}Box").value() for n in MEASURE_AXES), 1.)
        return SweepSettings(**values, correction_bounds=((0., 0.), *bounds, (0., 0.))), gains

    def start(self):
        ui = self.ui
        try:
            plans = self.sweep_plans()
            if not plans:
                return
            settings, gains = self.capture_parameters()
            settings.validate()
            for _, plan in plans:
                plan.validate(self.worker.bus.motors, settings)
            file_mode = ui.poseTabs.currentWidget() is ui.fileTab
            stamp = timestamp()
            if file_mode:
                if self.file_directory is None:
                    self.file_directory = find_session(self.root, self.file_poses) or new_session(self.root, self.file_poses)
                targets = {n: self.file_directory / f"P{n:02d}" / stamp for n, _ in plans}
            else:
                if self.manual_directory is None:
                    self.manual_directory = new_session(self.root)
                targets = {1: self.manual_directory}

            def completed_axis(number, axis, role, rows):
                name = f"onset_J{axis}_{role}.csv" if file_mode else f"onset_{stamp}_P01_J{axis}_{role}.csv"
                path = targets[number] / name
                try:
                    save_scan(path, rows)
                except OSError as error:
                    raise ScanStopped(f"姿态 {number} J{axis} 采集文件写入失败：{error}") from error
                self.axis_completed.emit(path, number, axis, role, rows)

            cancelled = Event()
            name = "trace.csv" if file_mode else f"trace_{stamp}.csv"
            traces = {number: target / name for number, target in targets.items()}
            if self.worker.submit("gravity_scan", (plans, cancelled, completed_axis, settings, gains, traces)):
                self.cancelled = cancelled
                self.append_status(f"开始采集姿态 {', '.join(str(n) for n, _ in plans)}，"
                                   f"轴 {', '.join(f'J{n}' for n in plans[0][1].axes)}，"
                                   f"扫力矩 {ui.rateBox.value():g} N·m/s，启动速度 {ui.onsetSpeedBox.value():g}°/s，"
                                   f"偏差保护 {ui.deviationBox.value():g}°。日志目录　{self.directory}")
                ui.captureGroup.setEnabled(False)
                ui.parametersGroup.setEnabled(False)
                ui.startButton.setEnabled(False)
                ui.fitButton.setEnabled(False)
                ui.cancelButton.setEnabled(True)
            else:
                self.append_status("控制线程忙，采集未开始。")
        except (ValueError, OSError) as error:
            self.append_status(f"无法开始采集：{error}")

    def cancel(self):
        if self.cancelled is not None:
            self.cancelled.set()
            self.ui.cancelButton.setEnabled(False)

    def reject(self):
        if self.cancelled is not None:
            self.cancel()
            return
        if self.process.state() != QtCore.QProcess.NotRunning:
            self.append_status("正在导出拟合结果，请等待拟合结束后关闭。")
        elif self.worker is None:
            super().reject()
        elif self.worker.submit("close"):
            self.close_after_release = True
        elif self.state is None or self.state.busy:
            self.append_status("设备操作正在进行，请等待回读。")
        else:
            self.append_status("请先支撑机械臂并执行六轴失能，待回读确认后再关闭。")

    def axis_saved(self, path, pose_number, axis, role, rows):
        if path.parent.parent.parent == self.file_directory:
            self.update_pose_status(pose_number)
        self.append_status(f"姿态 {pose_number}　J{axis} 正向 {rows[0][-2]:+.3f}、反向 {rows[1][-2]:+.3f}、中点 {rows[0][-1]:+.3f} N·m　{path}")

    def fit(self):
        start = self.directory or (self.root if self.root.exists() else PROJECT_DIR)
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, "选择重力标定会话目录", str(start))
        if directory:
            self.append_status(f"正在离线拟合　{directory}")
            self.ui.fitButton.setEnabled(False)
            self.process.start(sys.executable, [str(Path(__file__).with_name("fit_gravity.py")), directory,
                               "--max-shift-mm", str(self.ui.maxShiftBox.value()),
                               "--max-condition", str(self.ui.maxConditionBox.value())])

    def fit_finished(self, code, status):
        output = bytes(self.process.readAllStandardOutput()).decode("utf-8").strip()
        if output:
            self.append_status(output)
        if code or status == QtCore.QProcess.CrashExit:
            self.append_status(f"离线拟合进程未正常完成，退出码 {code}。")
        self.update_state(self.state)

    def fit_error(self, error):
        if error == QtCore.QProcess.FailedToStart:
            self.append_status(f"拟合程序未启动：{self.process.errorString()}")
            self.update_state(self.state)

    def update_state(self, state):
        was_holding = self.state and self.state.can_tune
        self.state = state
        if self.cancelled is not None and (state is None or not state.busy):
            self.cancelled = None
        ready = bool(state and state.can_tune and not state.busy)
        fitting = self.process.state() != QtCore.QProcess.NotRunning
        ui = self.ui
        connected = bool(state and state.opened)
        ui.deviceParamTab.setEnabled(self.worker is None)
        ui.canButton.setText("关闭 CAN FD" if self.worker else "打开 CAN FD")
        ui.canButton.setEnabled(self.worker is None or (connected and not state.busy and self.worker.can_close()))
        can_enable = bool(connected and not state.busy and self.worker.can_start_pv(state))
        ui.enableButton.setEnabled(can_enable and self.cancelled is None)
        ui.disableButton.setEnabled(connected and not self.close_after_release)
        ui.captureGroup.setEnabled(self.cancelled is None and not fitting)
        ui.parametersGroup.setEnabled(self.cancelled is None and not fitting)
        ui.readPoseButton.setEnabled(ready)
        has_poses = ui.poseTabs.currentWidget() is ui.manualTab or bool(self.file_numbers())
        ui.startButton.setEnabled((ready or can_enable) and self.cancelled is None and not fitting and has_poses)
        ui.cancelButton.setEnabled(self.cancelled is not None and not self.cancelled.is_set())
        ui.fitButton.setEnabled(self.cancelled is None and not fitting)
        ui.statusLabel.setText(state.message if state else self.idle_text)
        if ready and not was_holding and not ui.poseEdit.text():
            self.read_pose()
