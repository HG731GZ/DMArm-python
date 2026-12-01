"""单电机调参窗口。每次只向后台提交一个所选节点的操作。"""

from concurrent.futures import ThreadPoolExecutor

from PyQt5 import QtCore, QtWidgets

from dmarm.canfd.CanProcess import CanProcessLost
from dmarm.canfd.DMMotor import MODE_REGISTER
from dmarm.canfd.zlgcan import ZlgError
from .motion import command_frame
from .parameters import BAUD_RATES, FIELDS, MotorParamSet, parse_field
from .ui_MotorParamDialog import Ui_MotorParamDialog


class MotorParamDialog(QtWidgets.QDialog):
    completed = QtCore.pyqtSignal(str, object, str)

    def __init__(self, parent, bus):
        super().__init__(parent)
        self.ui = ui = Ui_MotorParamDialog()
        ui.setupUi(self)
        self.session = MotorParamSet(bus)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="MotorParamSet")
        self.values = None
        self.status_code = None
        self.busy = False
        self.streaming = self.recording = self.poll_pending = self.close_pending = False
        self.edits = {rid: getattr(ui, name) for rid, name in FIELDS.items()}
        self.completed.connect(self.finish_action)
        ui.nodeBox.currentIndexChanged.connect(self.select_node)
        ui.modeBox.currentIndexChanged.connect(self.update_buttons)
        for field in self.edits.values():
            field.textChanged.connect(self.update_buttons)
        for name in ("read", "write", "save", "enable", "disable", "zero"):
            getattr(ui, name + "Button").clicked.connect(lambda checked, op=name: self.start_action(op))
        ui.onceButton.clicked.connect(lambda: self.start_action("motion_once"))
        ui.streamButton.clicked.connect(lambda: self.start_action("disable" if self.streaming else "motion_start"))
        ui.recordButton.clicked.connect(lambda: self.start_action("log_stop" if self.recording else "log_start"))
        self.timer = QtCore.QTimer(self, interval=100)
        self.timer.timeout.connect(self.poll_motion)
        self.timer.start()
        self.select_node()

    @property
    def node(self):
        return self.ui.nodeBox.currentIndex() + 1

    def select_node(self):
        self.clear_values()
        for field in self.target_fields():
            field.setText("0")
        self.ui.message.setText(f"已选择 ID {self.node}，请读取参数。")

    def clear_values(self):
        self.values = None
        self.status_code = None
        self.ui.modeBox.setCurrentIndex(-1)
        for field in (*self.edits.values(), self.ui.baud, self.ui.acc, self.ui.dcc,
                      self.ui.position, self.ui.motorStatus, self.ui.velocity, self.ui.torque):
            field.clear()
        self.update_buttons()

    def update_buttons(self):
        ui = self.ui
        held = self.session.enabled_node is not None
        ready = self.values is not None and not self.busy
        writable = ready and not held and self.status_code == 0 and not self.recording
        changed = ready and (
            self.values[MODE_REGISTER] != ui.modeBox.currentIndex() + 1 or
            any(edit.text() != format(self.values[rid], ".9g") for rid, edit in self.edits.items()))
        ui.nodeBox.setEnabled(not self.busy and not held and not (self.streaming or self.recording))
        ui.readButton.setEnabled(not self.busy and not self.streaming)
        ui.settingsGroup.setEnabled(writable)
        ui.writeButton.setEnabled(writable and changed)
        ui.saveButton.setEnabled(writable and not changed)
        ui.enableButton.setEnabled(ready and not held and self.status_code != 1 and not changed)
        ui.disableButton.setEnabled(not self.busy)
        ui.zeroButton.setEnabled(writable and not changed)
        mode = self.values[MODE_REGISTER] if self.values is not None else None
        motion = ready and not changed and self.status_code == 1 and mode in (1, 2)
        for i, field in enumerate(self.target_fields()):
            field.setEnabled(not self.busy and not self.streaming and (mode == 1 or (mode == 2 and i < 2)))
        ui.frequencyBox.setEnabled(not self.streaming and not self.busy)
        ui.onceButton.setEnabled(motion and not self.streaming)
        ui.streamButton.setEnabled(not self.busy and (self.streaming or motion))
        ui.streamButton.setText("停止发送并失能" if self.streaming else "开始持续发送")
        ui.recordButton.setEnabled(not self.busy and (self.recording or (ready and not changed)))
        ui.recordButton.setText("停止记录" if self.recording else "开启记录")

    def target_fields(self):
        ui = self.ui
        return ui.cmdPosition, ui.cmdVelocity, ui.cmdTorque, ui.cmdKp, ui.cmdKd

    def poll_motion(self):
        if (self.recording or self.streaming) and not (self.busy or self.poll_pending):
            self.poll_pending = True
            self.executor.submit(self.execute, "motion_state", self.node, None)

    def changes(self):
        values = {MODE_REGISTER: self.ui.modeBox.currentIndex() + 1}
        values.update((rid, parse_field(rid, field.text())) for rid, field in self.edits.items())
        return {rid: value for rid, value in values.items() if value != self.values[rid]}

    def start_action(self, action):
        if self.busy:
            return
        changes = None
        if action == "write":
            try:
                changes = self.changes()
            except ValueError as error:
                self.ui.message.setText(str(error))
                return
        if action in ("motion_once", "motion_start"):
            mode = self.values[MODE_REGISTER]
            fields = self.target_fields() if mode == 1 else self.target_fields()[:2]
            try:
                targets = tuple(float(field.text()) for field in fields)
            except ValueError:
                self.ui.message.setText("请为各指令字段填写数值。")
                return
            try:
                command_frame(self.session.bus.motors[self.node], mode, targets)
            except ZlgError as error:
                self.ui.message.setText(str(error))
                return
            changes = (self.node, mode, targets, int(self.ui.frequencyBox.currentText()))
        if action == "zero":
            answer = QtWidgets.QMessageBox.question(self, "设定零点", f"将 ID {self.node} 的当前位置设为零点？",
                                                    defaultButton=QtWidgets.QMessageBox.No)
            if answer != QtWidgets.QMessageBox.Yes:
                return
        self.busy = True
        self.update_buttons()
        self.ui.message.setText(f"正在处理 ID {self.node} 的请求…")
        self.executor.submit(self.execute, action, self.node, changes)

    def execute(self, action, node, changes):
        session = self.session
        result = None
        error = ""
        try:
            if action in ("close", "release"):
                if action == "close" and session.enabled_node is not None:
                    if not session.bus.started:
                        raise ZlgError("CAN FD 通道已断开，无法确认电机失能")
                    session.disable(session.enabled_node)
                session.bus.close()
            elif action == "motion_state":
                result = session.bus.request(action)
            else:
                if not session.bus.started:
                    session.bus.open(listen_only=False)
                if action in ("motion_once", "motion_start"):
                    # 已使能的电机交给本窗口管理，发送结果不确定时也能执行失能。
                    session.enabled_node = node
                    result = session.bus.request(action, changes)
                elif action in ("log_start", "log_stop"):
                    result = session.bus.request(action, (node,))
                elif action == "write":
                    result = session.write(node, changes)
                else:
                    result = getattr(session, action)(node)
        except (ZlgError, CanProcessLost, OSError, ValueError) as exc:
            error = str(exc)
        self.completed.emit(action, result, error)

    def display_parameters(self, values):
        ui = self.ui
        self.values = values
        ui.modeBox.setCurrentIndex(values[MODE_REGISTER] - 1)
        for rid, field in self.edits.items():
            field.setText(format(values[rid], ".9g"))
        baud = values[35]
        ui.baud.setText(BAUD_RATES[baud] if baud < len(BAUD_RATES) else f"未知（{baud}）")
        ui.acc.setText(format(values[4], ".9g"))
        ui.dcc.setText(format(values[5], ".9g"))

    def finish_action(self, action, result, error):
        if action == "motion_state":
            self.poll_pending = False
        else:
            self.busy = False
        if error:
            if not self.session.bus.started and (self.streaming or self.recording):
                self.streaming = self.recording = False
                self.ui.rateLabel.setText("实测 — Hz")
                self.ui.recordLabel.setText("记录已中断")
            self.clear_values()
            message = f"ID {self.node}：{error}"
            if action == "write":
                message += "。部分参数可能已写入，请重新读取。"
            self.ui.message.setText(message)
            if action == "close" and self.session.enabled_node is not None:
                answer = QtWidgets.QMessageBox.question(
                    self, "失能未确认", f"{message}\n已通过现场物理停机确认，可以释放通道？",
                    defaultButton=QtWidgets.QMessageBox.No)
                if answer == QtWidgets.QMessageBox.Yes:
                    self.start_action("release")
            self.finish_pending_close()
            return
        if action in ("close", "release"):
            self.timer.stop()
            self.executor.shutdown(wait=True)
            super().reject()
            return
        if action in ("motion_state", "motion_once", "motion_start", "log_start", "log_stop"):
            streaming, self.recording, filename, count, hz, owned, notice = result
            if action in ("motion_start", "motion_once") or (self.streaming and not streaming):
                self.session.enabled_node = self.node if self.node in owned else None
            self.streaming = streaming
            self.ui.rateLabel.setText(f"实测 {hz:.0f} Hz" if streaming and hz else "实测 — Hz")
            if filename:
                label = "记录中" if self.recording else "已停止"
                self.ui.recordLabel.setText(f"{label} · {count} 帧 · log/{filename}")
            self.display_feedback(self.session.bus.motors[self.node].feedback)
            if notice:
                self.ui.message.setText(f"ID {self.node}：{notice}")
            elif action != "motion_state":
                messages = {"motion_once": "单次指令已应答", "motion_start": "正在持续发送",
                            "log_start": "已开启反馈记录", "log_stop": "反馈日志已关闭"}
                self.ui.message.setText(f"ID {self.node}：{messages[action]}。")
            self.update_buttons()
            self.finish_pending_close()
            return
        if action == "disable":
            self.streaming = False
            self.ui.rateLabel.setText("实测 — Hz")
        if action in ("read", "write"):
            values, result = result
            self.display_parameters(values)
        self.display_feedback(result)
        messages = {"read": "参数已读取", "write": "修改已写入并回读，可保存到电机",
                    "save": "已收到电机保存应答", "enable": "使能已确认",
                    "disable": "失能已确认", "zero": "设零已应答，位置已回读"}
        self.ui.message.setText(f"ID {self.node}：{messages[action]}。")
        self.update_buttons()
        self.finish_pending_close()

    def display_feedback(self, feedback):
        if feedback is not None:
            self.status_code = feedback.status
            self.ui.motorStatus.setText(feedback.status_text)
            if self.values is not None:
                self.ui.position.setText(format(feedback.position, ".7g"))
                self.ui.velocity.setText(format(feedback.velocity, ".7g"))
                self.ui.torque.setText(format(feedback.torque, ".7g"))

    def finish_pending_close(self):
        if self.close_pending and not self.busy:
            self.close_pending = False
            self.start_action("close")

    def reject(self):
        if self.busy:
            self.close_pending = True
        else:
            self.start_action("close")
