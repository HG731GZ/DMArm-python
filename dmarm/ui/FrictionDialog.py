"""单轴摩擦调参窗口，模式交接以 CAN 工作线程的回读为准。"""

from dataclasses import replace
from math import degrees

from PyQt5 import QtCore, QtGui, QtWidgets

from dmarm.canfd.DMMotor import LIMITS, MOTOR_MODELS, VELOCITY_HALF_RANGE_CODES
from dmarm.control.Robot_UR import Robot_UR
from .ui_FrictionDialog import Ui_FrictionDialog


class FrictionDialog(QtWidgets.QDialog):
    save_error = QtCore.pyqtSignal(str)

    def __init__(self, parent, settings, torque_steps, request_axis, log_directory):
        super().__init__(parent)
        self.ui = ui = Ui_FrictionDialog()
        ui.setupUi(self)
        self.start_text = ui.startButton.text()
        self.idle_text = ui.stateLabel.text()
        self.settings = settings
        self.torque_steps = torque_steps
        self.request_axis = request_axis
        self.log_directory = log_directory
        self.state = None
        self.finishing = False
        self.fields = {
            "stiction_nm": ui.assistBox,
            "reversal_gain": ui.reversalGainBox,
            "start_travel_rad": ui.startTravelBox,
            "min_speed_rad_s": ui.minSpeedBox,
            "max_speed_rad_s": ui.maxSpeedBox,
            "position_deadband_codes": ui.positionDeadbandBox,
            "reversal_confirm_ms": ui.reversalConfirmBox,
            "micro_assist_ratio": ui.microAssistBox,
        }
        self.speed_labels = {
            "min_speed_rad_s": ui.minSpeedValue,
            "max_speed_rad_s": ui.maxSpeedValue,
        }
        self.typed_speed_limits = set()
        for name, box in self.fields.items():
            box.valueChanged.connect(lambda value, field=name: self.commit_value(field, value))
            if name in self.speed_labels:
                box.lineEdit().textEdited.connect(lambda _, field=name: self.typed_speed_limits.add(field))
                box.editingFinished.connect(lambda field=name: self.finish_speed_edit(field))
        ui.axisBox.currentIndexChanged.connect(self.load_axis)
        ui.frictionEnabledBox.clicked.connect(self.set_tuning_friction)
        ui.startButton.clicked.connect(self.start_axis)
        ui.finishButton.clicked.connect(self.reject)
        ui.openLogButton.clicked.connect(self.open_log_directory)
        ui.openLogButton.setToolTip(str(log_directory))
        ui.openLogButton.setEnabled(log_directory.is_dir())
        self.load_axis()

    @property
    def node(self):
        return self.ui.axisBox.currentIndex() + 1

    def set_tuning_friction(self, enabled):
        self.settings.tuning_enabled = enabled

    def show_log_status(self, message):
        self.ui.logStatus.setText(message)
        self.ui.openLogButton.setEnabled(self.log_directory.is_dir())

    def open_log_directory(self):
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.log_directory))):
            self.show_log_status(f"无法打开日志目录：{self.log_directory}")

    def load_axis(self):
        self.typed_speed_limits.clear()
        index = self.node - 1
        params = self.settings.axes[index]
        _, speed_limit, torque_limit = LIMITS[MOTOR_MODELS[index]]
        for name, box in self.fields.items():
            if name in self.speed_labels:
                continue
            with QtCore.QSignalBlocker(box):
                if name == "stiction_nm":
                    box.setMaximum(torque_limit)
                    box.setSingleStep(self.torque_steps[index])
                box.setValue(getattr(params, name))
        self.show_start_travel_degrees(params.start_travel_rad)
        self.set_speed_range(speed_limit)
        self.update_state(self.state)

    def show_start_travel_degrees(self, travel_rad):
        self.ui.startTravelDegrees.setText(f"≈ {degrees(travel_rad):.3f}°")

    def set_speed_range(self, vmax):
        index = self.node - 1
        self.vmax = vmax
        self.speed_per_code = vmax / VELOCITY_HALF_RANGE_CODES / abs(Robot_UR.ratio[index])
        for name in self.speed_labels:
            box = self.fields[name]
            value = getattr(self.settings.axes[index], name)
            with QtCore.QSignalBlocker(box):
                box.setMaximum(VELOCITY_HALF_RANGE_CODES)
                box.setValue(round(value / self.speed_per_code))
            self.show_speed_limit(name, box.value(), value)

    def show_speed_limit(self, field, code, active_speed):
        speed = code * self.speed_per_code
        text = f"{speed:.5f} rad/s"
        if speed != active_speed:
            text += f"（现用 {active_speed:.5f} rad/s）"
        self.speed_labels[field].setText(text)

    def finish_speed_edit(self, field):
        # 旧阈值可能介于两码之间，手工输入同一整码也可提交，单纯移开焦点则保留原值。
        if field in self.typed_speed_limits:
            self.commit_value(field, self.fields[field].value())

    def commit_value(self, field, value):
        self.typed_speed_limits.discard(field)
        if not self.ui.parametersGroup.isEnabled():
            return
        node = self.node
        setting = float(value * self.speed_per_code) if field in self.speed_labels else value
        axis = replace(self.settings.axes[node - 1], **{field: setting})
        try:
            self.settings.save_axis(node, axis)
        except (OSError, ValueError) as error:
            self.load_axis()
            message = f"J{node} 参数未采用：{error}"
            self.ui.saveLabel.setText(message)
            self.save_error.emit(message)
            return
        if field in self.speed_labels:
            self.show_speed_limit(field, value, setting)
        elif field == "start_travel_rad":
            self.show_start_travel_degrees(setting)
        self.ui.saveLabel.setText(f"J{node} 参数已保存到 {self.settings.path.name}，控制周期使用新值。")

    def start_axis(self):
        if self.request_axis(self.node):
            self.ui.axisBox.setEnabled(False)
            self.ui.parametersGroup.setEnabled(False)
            self.ui.startButton.setEnabled(False)
            self.ui.stateLabel.setText(f"正在交接 J{self.node}，等待电机回读…")

    def reject(self):
        """完成、Esc 和窗口关闭统一等待最后一轴锁定；停止或失能同样能结束会话。"""
        if self.ui.parametersGroup.isEnabled():
            for box in self.fields.values():
                box.interpretText()
        self.finishing = True
        self.ui.parametersGroup.setEnabled(False)
        self.ui.axisBox.setEnabled(False)
        self.ui.startButton.setEnabled(False)
        self.ui.finishButton.setEnabled(False)

    def update_state(self, state):
        self.state = state
        if not self.isVisible():
            return
        active = state.tuning_axis if state else None
        busy = bool(state and state.busy)
        if self.finishing:
            self.ui.stateLabel.setText("正在结束调参，等待控制操作完成…")
            if not busy:
                if active is not None:
                    self.request_axis(None)
                else:
                    self.finishing = False
                    super().reject()
            return
        ready = bool(state and state.can_tune and not busy)
        editing = ready and active == self.node
        ui = self.ui
        ui.finishButton.setEnabled(True)
        ui.axisBox.setEnabled(not busy)
        ui.parametersGroup.setEnabled(editing)
        ui.frictionEnabledBox.setChecked(active == self.node and self.settings.tuning_enabled)
        ui.startButton.setEnabled(ready and not editing)
        ui.startButton.setText(f"切换至 J{self.node}" if active and active != self.node else self.start_text)
        if busy:
            ui.stateLabel.setText("正在执行控制操作，等待回读…")
        elif active is not None:
            ui.stateLabel.setText(f"J{active} 使用 MIT 调参，其余五轴已确认 PV 持位。")
        elif ready:
            ui.stateLabel.setText(f"已选择 J{self.node}，点击开始后锁定其余五轴。")
        else:
            ui.stateLabel.setText(self.idle_text)
        index = self.node - 1
        fb = state.motors[index][1] if state and state.opened and not state.faulted else None
        if fb:
            if self.vmax != fb.vmax:
                self.set_speed_range(fb.vmax)
            velocity = fb.velocity / Robot_UR.ratio[index]
            magnitude = abs(velocity) / self.speed_per_code
            ui.positionValue.setText(f"{fb.position_code} 码")
            ui.speedValue.setText(f"{fb.velocity_code} 码　{velocity:.5f} rad/s　幅值 {magnitude:g} 码")
        else:
            ui.positionValue.setText("—")
            ui.speedValue.setText("—")
        ui.torqueValue.setText(f"{state.tuning_friction_nm:.4f} N·m　×{state.tuning_stiction_gain:.2f}"
                               if editing else "—")
