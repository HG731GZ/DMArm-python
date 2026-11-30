"""单电机调参窗口。每次只向后台提交一个所选节点的操作。"""

from concurrent.futures import ThreadPoolExecutor

from PyQt5 import QtCore, QtWidgets

from dmarm.canfd.CanProcess import CanProcessLost
from dmarm.canfd.DMMotor import MODE_REGISTER
from dmarm.canfd.zlgcan import ZlgError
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
        self.edits = {rid: getattr(ui, name) for rid, name in FIELDS.items()}
        self.completed.connect(self.finish_action)
        ui.nodeBox.currentIndexChanged.connect(self.select_node)
        ui.modeBox.currentIndexChanged.connect(self.update_buttons)
        for field in self.edits.values():
            field.textChanged.connect(self.update_buttons)
        for name in ("read", "write", "save", "enable", "disable", "zero"):
            getattr(ui, name + "Button").clicked.connect(lambda checked, op=name: self.start_action(op))
        self.select_node()

    @property
    def node(self):
        return self.ui.nodeBox.currentIndex() + 1

    def select_node(self):
        self.clear_values()
        self.ui.message.setText(f"已选择 ID {self.node}，请读取参数。")

    def clear_values(self):
        self.values = None
        self.status_code = None
        self.ui.modeBox.setCurrentIndex(-1)
        for field in (*self.edits.values(), self.ui.baud, self.ui.acc, self.ui.dcc,
                      self.ui.position, self.ui.motorStatus):
            field.clear()
        self.update_buttons()

    def update_buttons(self):
        ui = self.ui
        held = self.session.enabled_node is not None
        ready = self.values is not None and not self.busy
        writable = ready and not held and self.status_code == 0
        changed = ready and (
            self.values[MODE_REGISTER] != ui.modeBox.currentIndex() + 1 or
            any(edit.text() != format(self.values[rid], ".9g") for rid, edit in self.edits.items()))
        ui.nodeBox.setEnabled(not self.busy and not held)
        ui.readButton.setEnabled(not self.busy)
        ui.settingsGroup.setEnabled(writable)
        ui.writeButton.setEnabled(writable and changed)
        ui.saveButton.setEnabled(writable and not changed)
        ui.enableButton.setEnabled(ready and not held and self.status_code != 1 and not changed)
        ui.disableButton.setEnabled(not self.busy)
        ui.zeroButton.setEnabled(writable and not changed)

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
            else:
                if not session.bus.started:
                    session.bus.open(listen_only=False)
                if action == "write":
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
        self.busy = False
        if error:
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
            return
        if action in ("close", "release"):
            self.executor.shutdown(wait=True)
            super().reject()
            return
        if action in ("read", "write"):
            values, result = result
            self.display_parameters(values)
        if result is not None:
            self.status_code = result.status
            self.ui.motorStatus.setText(result.status_text)
            if self.values is not None:
                self.ui.position.setText(format(result.position, ".7g"))
        messages = {"read": "参数已读取", "write": "修改已写入并回读，可保存到电机",
                    "save": "已收到电机保存应答", "enable": "使能已确认",
                    "disable": "失能已确认", "zero": "设零已应答，位置已回读"}
        self.ui.message.setText(f"ID {self.node}：{messages[action]}。")
        self.update_buttons()

    def reject(self):
        self.start_action("close")
