"""UR 同构主端窗口。选择 dmarm 解释器后直接运行本文件。"""

from math import degrees, isnan, pi
from datetime import datetime
import sys

from PyQt5 import QtCore, QtGui, QtWidgets

from dmarm import ARM_MODEL_URDFS, PROJECT_DIR
from dmarm.canfd.CanConfig import (
    CANFD_CHANNEL_INDEX, CANFD_DEVICE_INDEX, CAN_CYCLE_DELAY_S as CAN_CYCLE_DELAY_S,
    QUERY_TIMEOUT_S, VELOCITY_CALIBRATION_FILE, create_joint_can_bus,
)
from dmarm.canfd.CanWorker import ALL, JOINTS, CanWorker, ForceMode
from dmarm.control.ArmController import ArmController
from dmarm.control.FreeSpacePredictor import PredictionConfig
from dmarm.control.FrictionCompensation import FrictionCompensation, FrictionSettings
from dmarm.control.FrictionTuningLog import FrictionTuningLog
from dmarm.control.Robot_UR import ArmModels, Robot_UR
from dmarm.teleop.TeleopLog import TeleopLog
from dmarm.teleop.SlaveTorque import MasterTorqueEstimator
from dmarm.teleop.TeleopPublisher import TeleopPublisher
from dmarm.teleop.UdpClass import UdpClass
from dmarm.ui.FrictionDialog import FrictionDialog
from dmarm.ui.ui_Form1 import Ui_Form1
from dmarm.ui.ui_ZeroDialog import Ui_ZeroDialog

CANFD_USE_TX_QUEUE = True  # CAN FD 周期发送方式，True 为队列发送，False 为直接批发
UDP_LOCAL_IP = "192.168.1.5"  # 主端监听地址
UDP_LOCAL_PORT = 6005  # 主端监听端口
UDP_REMOTE_IP = "192.168.1.14"  # 从端目的地址
UDP_REMOTE_PORT = 5005  # 从端目的端口
UDP_SEND_PERIOD_MS = 5  # 主端命令发送间隔，单位 ms
UDP_TIMEOUT_S = 1.0  # 从端状态新鲜时限，单位 s；运动联调前按现场确认
SLAVE_TORQUE_MODEL = PROJECT_DIR / "config" / "gravity_residual_udp_200hz.onnx"  # 主端 CPU 推理的 49 帧 GRU
TELEOP_LOG_ENABLED = True  # 遥操作时等从端开启跟随后自动记录 CSV，设为 False 时可用按钮手动记录
POSE_PERIOD_S = 0.10  # 连续读取失能姿态的轮间隔，单位 s
UI_REFRESH_MS = 10  # 界面快照刷新间隔，单位 ms
POSE_DISPLAY_MS = 50  # 主从姿态图、关节表、电机反馈及 UDP 统计的显示间隔，单位 ms
ARM_MODEL_PATHS = ARM_MODEL_URDFS  # 按示教器连接状态选用的主端 URDF
SLAVE_MODEL_OPACITY = 0.40  # 从端模型不透明度，无量纲，0 为全透明，1 为实心
PYTHON_SWITCH_INTERVAL_S = 0.00025  # 主进程中控制、UDP、日志和界面线程的切换间隔，单位 s

# 按 J1～J6 排列，False 关闭该轴的重力分量，重启主窗生效。
GRAVITY_AXES = (True, True, True, True, True, True)
GRAVITY_GAIN = (1.0, 1.05, 1.05, 1.1, 1.05, 1.0)  # J1～J6 的电机侧重力补偿系数，无量纲，1.0 表示使用模型原值

VELOCITY_CALIBRATION_ENABLED = True  # 六轴反馈速度 v 的零偏和死区开关，位置差分估速独立运行
VELOCITY_CALIBRATION_PATH = VELOCITY_CALIBRATION_FILE  # 静止标定脚本写入，主端打开 CAN 时读取

FRICTION_CONFIG_PATH = PROJECT_DIR / "config" / "friction_params.json"  # 逐轴保存位置死区（码）、一码折返确认时长（ms）、助力和速度窗等参数
FRICTION_TUNING_LOG_DIR = PROJECT_DIR / "logs" / "friction_tuning"  # 手动调轴时逐拍记录的 CSV 目录
FRICTION_REST_TIME_S = 0.08  # 按位置码确认停稳的时间，也是起动后无同向位移进展的撤力时限，单位 s
FRICTION_RISE_TIME_S = 0.020  # 助力上升一个 Tₛ 所需的最短时间，单位 s，位置和速度助力共用
FRICTION_TUNING_STEP_NM = (0.03, 0.03, 0.03, 0.01, 0.01, 0.01)  # J1～J6 窗口力矩调节步长，单位 N·m

FORCE_FEEDBACK_REQUIRES_SLAVE_FOLLOW = True  # True 时从端 teleop_state 为 0 会关闭力反馈并禁用按钮
FORCE_FEEDBACK_SPEED_LIMIT_RAD_S = (1.0, 1.0, 1.0, 2.0, 2.0, 3.0)  # 重力补偿加力反馈时 J1～J6 的关节速率上限，单位 rad/s
# J1～J6 反馈先合成弹簧和阻尼，再按关节侧上限限幅。
FORCE_FEEDBACK_STIFFNESS_NM_PER_RAD = (40.0, 40.0, 40.0, 15.0, 15.0, 15.0)  # 关节刚度，单位 N·m/rad
FORCE_FEEDBACK_DAMPING_NM_S_PER_RAD = (0.10, 0.10, 0.10, 0.05, 0.05, 0.05)  # 主端本地阻尼，力矩为负系数乘实测关节速度，单位 N·m·s/rad
FORCE_FEEDBACK_MAX_AGE_S = 0.05  # 主端六轴反馈和从端外力回放源采样的有效时限，单位 s
FORCE_FEEDBACK_VELOCITY_FILTER_S = 0.010  # 日志中速度差的一阶低通时间常数，单位 s；本地阻尼直接使用主端实测速度
# J1～J6 阻抗与外力回放共用的关节侧对称上限，单位 N·m；0 关闭该轴力反馈。
FORCE_FEEDBACK_LIMIT_NM = (6, 6, 6, 2, 2, 0)
# 五轮空载验证数据的环境力矩中位数和扣零后绝对值 P99，单位 N·m。手动空载置零可替换零点。
TORQUE_REPLAY_ZERO_NM = (0.201386, 0.014944, 0.268035, 0.049904, 0.018823, 0.054108)
TORQUE_REPLAY_DEADBAND_NM = (8.094460, 7.138661, 6.048574, 1.539063, 1.934154, 1.517903)
TORQUE_REPLAY_GAIN = (6 / 24, 6 / 32, 6 / 24, 2 / 12, 2 / 12, 2 / 12)  # 主从端逐轴力矩上限之比，无量纲
# 二十轮空载训练的 |原始目标角－从端实际角|，从 P99 到最大值逐渐切为弹簧，单位 rad。
HYBRID_ANGLE_START_RAD = (0.042822993, 0.026934183, 0.046808408, 0.021116972, 0.024115957, 0.029742639)
HYBRID_ANGLE_FULL_RAD = (0.062019628, 0.077006816, 0.063842319, 0.047292060, 0.046217850, 0.047010011)
HYBRID_RELEASE_GAIN = 0.5  # 回放对主端做正功且原始目标跟踪偏差缩小时保留的回放比例，1 表示完整保留
FEEDBACK_ENERGY_LIMIT_ENABLED = False  # True 开启反馈能量限幅，False 仅记录能量收支；重启主端生效
# 主端反馈端口的最大可回送储能，单位 J。初始为零，上限取六轴弹簧在各自过渡起点的总势能。
FEEDBACK_ENERGY_CAPACITY_J = sum(0.5 * k * e**2 for k, e in
                                 zip(FORCE_FEEDBACK_STIFFNESS_NM_PER_RAD, HYBRID_ANGLE_START_RAD))

UR_HOME_RAD = (-pi/2, -pi/2, -pi/2, -pi/2, pi/2, 0)  # DH 预设关节角，单位 rad
PV_SPEED_LIMIT_RAD_S = 0.5  # PV 位置指令的速度上限，单位 rad/s


def create_can_bus(*, raw_velocity=False):
    """主窗口和静止标定使用相同的设备配置和周期收发进程。"""
    return create_joint_can_bus(VELOCITY_CALIBRATION_PATH, VELOCITY_CALIBRATION_ENABLED, raw_velocity=raw_velocity)


class MainWindow(QtWidgets.QMainWindow):
    limits_warning = QtCore.pyqtSignal(str)
    friction_log_message = QtCore.pyqtSignal(str)
    teleop_log_message = QtCore.pyqtSignal(str)
    teleop_log_error = QtCore.pyqtSignal(object, str)
    # 两个 ID 使用 Python 整数传递，保留完整的 64 位。
    udp_session_changed = QtCore.pyqtSignal(str, object, object)

    def __init__(self):
        super().__init__()
        self.ui = ui = Ui_Form1()
        ui.setupUi(self)
        self.limits_warning.connect(self.show_limits_warning, QtCore.Qt.QueuedConnection)
        self.prediction_config = PredictionConfig.load()
        self.prediction_model = self.prediction_config.model_parameters()
        self.friction_settings = FrictionSettings(FRICTION_CONFIG_PATH)
        self.friction_dialog = FrictionDialog(self, self.friction_settings, FRICTION_TUNING_STEP_NM,
                                              self.request_tuning_axis, FRICTION_TUNING_LOG_DIR)
        self.friction_dialog.save_error.connect(ui.frameLog.appendPlainText)
        self.friction_log_message.connect(self.friction_dialog.show_log_status, QtCore.Qt.QueuedConnection)
        self.friction_log_message.connect(ui.frameLog.appendPlainText, QtCore.Qt.QueuedConnection)
        ui.frictionButton.clicked.connect(self.open_friction_dialog)
        self.arm_models = ArmModels(ARM_MODEL_PATHS)
        self.set_display_model(False)
        self.display_state = None
        self.worker = None
        self.udp = None
        self.last_session_ids = {}
        self.displayed_torque = None
        self.torque_estimator = MasterTorqueEstimator(SLAVE_TORQUE_MODEL, angle_start=HYBRID_ANGLE_START_RAD,
                                                      angle_full=HYBRID_ANGLE_FULL_RAD, free_zero=TORQUE_REPLAY_ZERO_NM)
        self.drawn_models = (None, None)
        self.closing_window = False
        ui.channelLabel.setText(f"设备 {CANFD_DEVICE_INDEX}  /  通道 {CANFD_CHANNEL_INDEX}  ·  1 / 5 Mbit/s")
        ui.localEndpoint.setText(f"本机  {UDP_LOCAL_IP}:{UDP_LOCAL_PORT}")
        ui.remoteAddress.setText(f"从端  {UDP_REMOTE_IP}")
        ui.remotePort.setValue(UDP_REMOTE_PORT)
        for table in (ui.feedbackTable, ui.anglesTable):
            table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        for column in (0, 7, 8):
            ui.anglesTable.horizontalHeader().setSectionResizeMode(column, QtWidgets.QHeaderView.ResizeToContents)
        self.timer = QtCore.QTimer(self, interval=UI_REFRESH_MS)
        self.timer.timeout.connect(self.refresh)
        self.timer.start()
        self.display_timer = QtCore.QTimer(self, interval=POSE_DISPLAY_MS)
        self.display_timer.timeout.connect(self.refresh_master_display)
        self.display_timer.timeout.connect(self.refresh_pose_display)
        self.display_timer.start()
        ui.udpButton.clicked.connect(self.toggle_udp)
        ui.zeroSlaveTorqueButton.clicked.connect(self.set_slave_unloaded)
        ui.syncButton.clicked.connect(lambda: self.command("sync", (self.udp,)))
        ui.followButton.clicked.connect(self.toggle_follow)
        ui.openButton.clicked.connect(self.toggle_device)
        ui.readAllButton.clicked.connect(lambda: self.command("read"))
        ui.trackPose.clicked.connect(lambda on: self.command("pose_on" if on else "pose_off"))
        ui.enableButton.clicked.connect(lambda: self.command("enable"))
        ui.disableButton.clicked.connect(lambda: self.command("disable_all"))
        ui.clearButton.clicked.connect(lambda: self.command("clear"))
        ui.sendButton.clicked.connect(self.toggle_sending)
        ui.mitButton.clicked.connect(lambda: self.command("mit"))
        ui.pvButton.clicked.connect(lambda: self.command("pv"))
        ui.gravityButton.clicked.connect(self.toggle_gravity)
        ui.frictionToggleButton.clicked.connect(self.toggle_friction)
        ui.forceFeedbackButton.clicked.connect(lambda: self.toggle_force_feedback(ForceMode.IMPEDANCE))
        ui.torqueReplayButton.clicked.connect(lambda: self.toggle_force_feedback(ForceMode.REPLAY))
        ui.homeButton.clicked.connect(lambda: self.command("home"))
        ui.toolMitButton.clicked.connect(lambda: self.command("tool_mit"))
        ui.toolPvtButton.clicked.connect(lambda: self.command("tool_pvt"))
        self.lock_buttons = [getattr(ui, f"lockJ{n}") for n in JOINTS]
        for node, button in zip(JOINTS, self.lock_buttons):
            button.clicked.connect(lambda checked, n=node: self.toggle_lock(n))
        self.zero_dialog = QtWidgets.QDialog(self)
        self.zero_ui = Ui_ZeroDialog()
        self.zero_ui.setupUi(self.zero_dialog)
        ui.zeroButton.clicked.connect(self.open_zero_dialog)
        self.zero_ui.jointBox.currentIndexChanged.connect(
            lambda index: self.zero_ui.applyButton.setEnabled(index >= 0))
        self.zero_ui.cancelButton.clicked.connect(self.zero_dialog.reject)
        self.zero_ui.applyButton.clicked.connect(self.zero_dialog.accept)
        self.zero_dialog.accepted.connect(self.set_selected_zero)
        self.tool_fields = (ui.toolValue0, ui.toolValue1, ui.toolValue2, ui.toolValue3,
                            ui.toolValue4, ui.toolValue5, ui.toolValue6, ui.toolValue7)
        self.teleop_log_message.connect(ui.frameLog.appendPlainText)
        self.udp_session_changed.connect(self.log_udp_session, QtCore.Qt.QueuedConnection)
        self.teleop_log_error.connect(self.log_write_failed)
        self.teleop_log = TeleopLog(PROJECT_DIR / "logs", self.teleop_log_message.emit, self.teleop_log_error.emit)
        self.friction_log = FrictionTuningLog(FRICTION_TUNING_LOG_DIR, self.friction_log_message.emit)
        self.publisher = TeleopPublisher(UDP_SEND_PERIOD_MS / 1000, QUERY_TIMEOUT_S, TELEOP_LOG_ENABLED,
                                        self.latest_state, self.teleop_log, self.teleop_log_message.emit)
        ui.publishMaster.toggled.connect(self.publisher.set_publishing)
        ui.logButton.clicked.connect(self.publisher.set_recording)
        self.teleop_log.start()
        self.friction_log.start()
        self.publisher.start()
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.publisher.close)
        QtWidgets.QApplication.instance().aboutToQuit.connect(self.friction_log.close)

    def latest_state(self):
        worker = self.worker
        return worker.latest_state() if worker else None

    def set_display_model(self, attached):
        self.pendant_connected = attached
        self.ui.armView.set_model(self.arm_models.paths[attached], self.arm_models.models[attached].assembly,
                                  SLAVE_MODEL_OPACITY)
        self.last_feedback = None
        # 即使从端此时断流，也在下一次刷新时重画对应姿态并更新表格。
        self.displayed_frame = object()
        self.ui.armView.master = self.ui.armView.slave = None

    def toggle_device(self):
        if self.worker is None:
            self.open_device()
        else:
            self.close_device()

    def toggle_udp(self):
        if self.udp:
            self.close_udp()
            return
        try:
            self.udp = UdpClass((UDP_LOCAL_IP, UDP_LOCAL_PORT),
                                (UDP_REMOTE_IP, self.ui.remotePort.value()), UDP_TIMEOUT_S,
                                session_changed=self.udp_session_changed.emit,
                                torque_estimator=self.torque_estimator,
                                command_history_s=(UDP_TIMEOUT_S + max(self.prediction_model.delay)
                                                   + 2 * self.prediction_model.step_s))
        except OSError as error:
            self.ui.udpStatus.setText(f"打开 UDP 失败：{error}")
            return
        self.udp.start()
        self.publisher.set_link(self.udp)
        if self.worker is not None:
            self.worker.slave_link = self.udp
        self.ui.remotePort.setEnabled(False)
        self.ui.udpButton.setText("关闭 UDP")
        self.refresh_pose_display()
        self.refresh()

    def close_udp(self):
        self.publisher.set_link(None)
        self.ui.publishMaster.setChecked(False)
        if self.worker is not None:
            self.worker.slave_link = None
        self.udp.close()
        self.udp = None
        self.ui.udpButton.setText("打开 UDP")
        self.ui.remotePort.setEnabled(True)
        self.ui.udpStatus.setText("UDP 未打开")
        self.refresh_pose_display()
        self.refresh_udp()

    def log_write_failed(self, first_sample, message):
        self.ui.frameLog.appendPlainText(message)
        self.publisher.log_failed(first_sample)

    def log_udp_session(self, side, master_id, slave_id):
        current = master_id if side == "主端" else slave_id
        previous = self.last_session_ids.get(side)
        if previous is None:
            event = "会话开始" if side == "主端" else "首次收到会话"
        elif previous == current:
            event = "重新接入原会话"
        else:
            event = f"会话重启（原 ID {previous}）"
        self.last_session_ids[side] = current
        stamp = datetime.now().strftime("%H:%M:%S")
        self.ui.frameLog.appendPlainText(
            f"[{stamp}] UDP {side}{event}  主端 ID {master_id or '未发布'}  从端 ID {slave_id or '尚未收到'}"
        )

    def toggle_follow(self):
        if self.worker.state.remote_action:
            self.command("remote_off")
        else:
            self.command("follow", (self.udp,))

    def set_slave_unloaded(self):
        estimate = self.udp.torque.set_unloaded() if self.udp else None
        if estimate is None:
            self.ui.frameLog.appendPlainText("当前没有有效的从端外力矩估计，本次未置零。")
        else:
            values = "，".join(f"{value:.3f}" for value in estimate.values)
            self.ui.frameLog.appendPlainText(f"从端已按空载置零，J1～J6 零点（N·m）：{values}")
        self.refresh_pose_display()

    def refresh_pose_display(self):
        link = self.udp
        frame, estimate, _ = link.feedback_sample() if link else (None, None, None)
        self.ui.zeroSlaveTorqueButton.setEnabled(estimate is not None)
        if frame is not self.displayed_frame or estimate is not self.displayed_torque:
            self.show_slave_frame(frame, estimate)
            self.displayed_frame = frame
            self.displayed_torque = estimate
        view = self.ui.armView
        models = (view.master, view.slave)
        if models != self.drawn_models:
            self.ui.masterLegend.setEnabled(view.master is not None)
            self.ui.slaveLegend.setEnabled(view.slave is not None)
            self.ui.assemblyPreviewLabel.setVisible(view.master is None and view.slave is None)
            view.update()
            self.drawn_models = models
        if link:
            last = link.latest
            status = "等待有效从端帧"
            if last:
                stamp = datetime.fromtimestamp(last.wall_time).strftime("%H:%M:%S.%f")[:-3]
                grip = ", ".join("无效" if isnan(v) else f"{v:.3f}" for v in last.grip)
                status = (f"{link.peer[0]}:{link.peer[1]}  末帧 {stamp}  "
                          f"{'在线' if frame else '断流'}  遥操作 {last.teleop_state}  "
                          f"夹爪[开度, 原始电流, 原始位置] [{grip}]")
            self.ui.udpStatus.setText(f"{status}  RX {link.rx}  TX {link.tx}  丢弃 {link.rejected}")

    def refresh_udp(self, state=None):
        recording = self.publisher.log_mode is not None
        self.ui.logButton.setChecked(recording)
        self.ui.logButton.setText("停止记录" if recording else "记录日志")
        publishing = self.publisher.publishing
        if self.ui.publishMaster.isChecked() != publishing:
            with QtCore.QSignalBlocker(self.ui.publishMaster):
                self.ui.publishMaster.setChecked(publishing)
        link = self.udp
        if link and (link.overspeed_tripped or link.error):
            reason = "关节超速保护已关闭 UDP" if link.overspeed_tripped else link.error
            self.close_udp()
            self.ui.udpStatus.setText(reason)
            return
        publish_ready = bool(link and self.publisher.master_ready(state))
        active = bool(state and state.remote_action)
        tuning = bool(state and state.tuning_axis is not None)
        self.ui.publishMaster.setEnabled(publishing or (publish_ready and not state.busy and not tuning))
        ready = bool(state and link and link.fresh() and state.streaming
                     and state.coherent and not state.busy and not tuning
                     and not state.uncertain and not state.faulted and set(JOINTS) <= state.owned)
        self.ui.syncButton.setEnabled(ready and not active)
        self.ui.followButton.setEnabled(active or ready)
        self.ui.followButton.setText("停止遥操作" if active else "持续跟随从端")

    def toggle_sending(self):
        self.command("stop" if self.worker.state.streaming else "start")

    def toggle_gravity(self):
        self.command("gravity_off" if self.worker.state.gravity else "gravity_on")

    def toggle_friction(self):
        self.set_global_friction(not self.friction_settings.enabled)

    def set_global_friction(self, enabled):
        self.friction_settings.enabled = enabled
        self.ui.frictionToggleButton.setText("关闭摩擦补偿" if enabled else "开启摩擦补偿")

    def toggle_force_feedback(self, mode):
        if self.worker.state.force_mode is mode:
            self.command("force_off")
        else:
            self.command("force_on", (self.udp, mode))

    def toggle_lock(self, node):
        mode, _ = self.worker.state.motors[node - 1]
        self.command("unlock" if mode == "PV" else "lock", (node,))

    def open_friction_dialog(self):
        self.set_global_friction(False)
        self.friction_dialog.show()
        self.friction_dialog.raise_()
        self.friction_dialog.activateWindow()
        self.refresh()

    def request_tuning_axis(self, node):
        if self.worker is None:
            return False
        if node is None:
            return self.worker.submit("tune_end")
        # 调的是本机手感，先停发主端姿态，避免从端跟着调试动作运动。
        self.ui.publishMaster.setChecked(False)
        accepted = self.worker.submit("tune_axis", (node,))
        self.refresh()
        return accepted

    def open_zero_dialog(self):
        self.zero_ui.jointBox.setCurrentIndex(-1)
        self.zero_dialog.show()
        self.zero_dialog.raise_()
        self.zero_dialog.activateWindow()

    def set_selected_zero(self):
        index = self.zero_ui.jointBox.currentIndex()
        if index >= 0 and self.ui.zeroButton.isEnabled():
            self.command("zero", (JOINTS[index],))

    def command(self, action, nodes=()):
        if self.worker is not None:
            self.worker.submit(action, nodes)
            self.refresh()

    def open_device(self):
        try:
            bus = create_can_bus()
            bus.device.set_force_speed_limits(FORCE_FEEDBACK_SPEED_LIMIT_RAD_S, Robot_UR.ratio)
            controller = ArmController(UR_HOME_RAD, GRAVITY_GAIN, GRAVITY_AXES,
                                       arm_models=ArmModels(ARM_MODEL_PATHS),
                                       force_stiffness=FORCE_FEEDBACK_STIFFNESS_NM_PER_RAD,
                                       force_damping=FORCE_FEEDBACK_DAMPING_NM_S_PER_RAD,
                                       force_velocity_filter_s=FORCE_FEEDBACK_VELOCITY_FILTER_S,
                                       force_limit=FORCE_FEEDBACK_LIMIT_NM,
                                       replay_deadband=TORQUE_REPLAY_DEADBAND_NM, replay_gain=TORQUE_REPLAY_GAIN,
                                       replay_release_gain=HYBRID_RELEASE_GAIN,
                                       feedback_energy_capacity=FEEDBACK_ENERGY_CAPACITY_J,
                                       force_prediction_enabled=self.prediction_config.enabled,
                                       force_prediction_weight=self.prediction_config.position_weight,
                                       free_space_parameters=self.prediction_model)
            friction = FrictionCompensation(
                self.friction_settings, rest_time_s=FRICTION_REST_TIME_S, rise_time_s=FRICTION_RISE_TIME_S,
                rest_code_ranges=tuple(bus.motors[node].rest_velocity_code_range for node in JOINTS),
            )
            self.worker = CanWorker(
                bus, self.ui.listenOnly.isChecked(), speed_limit=PV_SPEED_LIMIT_RAD_S,
                pose_period=POSE_PERIOD_S, queued_cycles=CANFD_USE_TX_QUEUE,
                friction=friction, friction_log=self.friction_log,
                force_feedback_max_age=FORCE_FEEDBACK_MAX_AGE_S,
                feedback_energy_limit_enabled=FEEDBACK_ENERGY_LIMIT_ENABLED,
                force_requires_slave_follow=FORCE_FEEDBACK_REQUIRES_SLAVE_FOLLOW,
                controller=controller, slave_link=self.udp, limits_warning=self.limits_warning.emit,
            )
        except (OSError, ValueError) as error:
            self.ui.controlStatus.setText(f"参数错误：{error}")
            return
        self.worker.start()
        self.timer.start()
        self.refresh()

    def show_limits_warning(self, message):
        QtWidgets.QMessageBox.warning(self, "电机量程不匹配", message)

    def refresh(self):
        worker = self.worker
        if worker is None:
            self.refresh_udp()
            self.friction_dialog.update_state(None)
            return
        state, messages = worker.snapshot()
        self.display_state = state
        alive = worker.is_alive()
        attached = alive and state.opened and state.pendant_connected
        if attached != self.pendant_connected:
            self.set_display_model(attached)
        self.refresh_udp(state)
        self.friction_dialog.update_state(state)
        if messages:
            self.ui.frameLog.appendPlainText("\n".join(messages))
        self.ui.rxCount.setText(f"TX {state.tx}  RX {state.rx}  失败 {state.failed}")
        self.ui.controlStatus.setText(
            f"周期 {state.cycles} 次 · {state.hz:.1f} Hz  |  {state.message}")
        self.statusBar().showMessage(state.message)
        ui = self.ui
        control = alive and state.opened and not worker.listen_only
        ready = control and not state.busy and not state.uncertain and not state.faulted and state.tuning_axis is None
        idle = ready and not state.owned and not state.streaming
        ui.trackPose.setEnabled(idle and state.first_read)
        ui.trackPose.setChecked(state.tracking)
        idle = idle and not state.tracking
        ui.openButton.setText("关闭设备" if alive else "打开设备")
        ui.openButton.setEnabled(not alive or (state.opened and worker.can_close()))
        ui.listenOnly.setEnabled(not alive)
        ui.readAllButton.setEnabled(idle)
        ui.enableButton.setEnabled(idle and state.coherent and state.verified == state.active_nodes)
        ui.clearButton.setEnabled(idle)
        ui.disableButton.setEnabled(control)
        ui.sendButton.setText("停止发送" if state.streaming else "开始发送")
        ui.sendButton.setEnabled((control and state.streaming) or (ready and state.owned == state.active_nodes))
        powered = ready and state.coherent and state.owned == state.active_nodes
        for btn in (ui.mitButton, ui.pvButton):
            btn.setEnabled((idle and set(JOINTS) <= state.verified) or powered)
        can_zero = ready and state.coherent and state.first_read and not (state.streaming or state.tracking)
        ui.zeroButton.setEnabled(can_zero)
        if self.zero_dialog.isVisible() and not can_zero:
            self.zero_dialog.reject()
        active = ready and state.streaming and state.coherent
        six_active = active and set(JOINTS) <= state.owned
        modes = [mode for mode, _ in state.motors[:6]]
        ui.gravityButton.setEnabled(six_active)
        ui.gravityButton.setText("关闭重力补偿" if state.gravity else "开启重力补偿")
        force_frame, estimate = worker.force_feedback_sample(self.udp)
        for button, mode in ((ui.forceFeedbackButton, ForceMode.IMPEDANCE), (ui.torqueReplayButton, ForceMode.REPLAY)):
            selected = state.force_mode is mode
            button.setEnabled(ready and (selected or worker.can_reflect_force(state, mode, force_frame, estimate)))
            button.setText(("关闭" if selected else "开启") + mode.value)
        ui.homeButton.setEnabled(six_active)
        for button in (ui.toolMitButton, ui.toolPvtButton):
            button.setEnabled(idle and 7 in state.verified)
        for node, button, mode in zip(JOINTS, self.lock_buttons, modes):
            button.setEnabled(powered and mode in ("MIT", "PV"))
            button.setText(f"J{node} 释放" if mode == "PV" and node in state.owned else f"J{node} 锁定")
        if alive and state.uncertain:
            ui.deviceStatus.setText("失能未确认")
        elif state.faulted:
            ui.deviceStatus.setText("设备通信异常")
        elif state.opened and 7 not in state.active_nodes:
            ui.deviceStatus.setText("已连接 · 末端示教器未连接")
        elif state.opened:
            ui.deviceStatus.setText("已连接 · 只听" if worker.listen_only else "已连接")
        else:
            ui.deviceStatus.setText("正在打开" if alive else "未连接")
        if not alive:
            worker.join()
            self.worker = None
            self.display_state = None
            if self.closing_window:
                QtCore.QTimer.singleShot(0, self.close)

    def refresh_master_display(self):
        state = self.display_state
        available = state is not None and state.opened and not state.faulted
        feedback = state.motors if available else (("—", None),) * len(ALL)
        if not available and feedback == self.last_feedback:
            return
        if feedback != self.last_feedback:
            self.show_feedback(feedback)
            self.last_feedback = feedback
        commands = state.commands if available else (None,) * len(JOINTS)
        for node, (mode, _), value in zip(JOINTS, feedback, commands):
            unit = "rad" if mode == "PV" else "N·m"
            self.ui.anglesTable.item(node - 1, 5).setText("—" if value is None else f"{value:.3f} {unit}")

    def show_feedback(self, motors):
        joints = [fb for _, fb in motors[:6]]
        model = self.arm_models.pose(*Robot_UR.joint_state(joints), self.pendant_connected) if all(joints) else None
        view = self.ui.armView
        view.master = model
        table = self.ui.anglesTable
        for i in range(6):
            values = ("—", "—", "—") if model is None else (
                f"{degrees(model.Angle[i]):.2f}", f"{model.Velocity[i]:.3f}", f"{model.Tau_G_Motor[i]:.3f}")
            for col, value in zip((1, 3, 4), values):
                table.item(i, col).setText(value)
        hot = QtGui.QBrush(QtGui.QColor("#ffc4c4"))
        for node, (mode_text, fb) in enumerate(motors, 1):
            if fb is None:
                fields = ["—"] * 6
            else:
                fields = [f"{fb.position:.4f}", f"{fb.velocity:.4f}", f"{fb.torque:.4f}",
                          str(fb.mos), str(fb.rotor), fb.status_text]
            if node <= 6:
                for column, value in enumerate([*fields, mode_text], 1):
                    self.ui.feedbackTable.item(node - 1, column).setText(value)
                for column in (4, 5):
                    over = fb is not None and (fb.mos if column == 4 else fb.rotor) > 60
                    self.ui.feedbackTable.item(node - 1, column).setBackground(hot if over else QtGui.QBrush())
            else:
                fields[0] = f"{degrees(fb.position):.2f}" if fb else "—"
                fields.insert(3, f"{fb.grip_force:.2f}" if fb else "—")
                for label, value in zip(self.tool_fields, [*fields, mode_text]):
                    label.setText(value)
                for label, value in zip(self.tool_fields[4:6], (fb.mos, fb.rotor) if fb else (0, 0)):
                    label.setStyleSheet("background-color: #ffc4c4" if value > 60 else "")

    def show_slave_frame(self, frame, estimate):
        """显示当前反馈以及同一连续段中最近可用的环境侧外力矩估计。"""
        model = self.arm_models.pose(frame.q, frame.dq, self.pendant_connected) if frame and frame.has_motion else None
        self.ui.armView.slave = model
        table = self.ui.anglesTable
        for i in range(6):
            angle = speed = torque = "—"
            if frame:
                angle = f"{degrees(model.Angle[i]):.2f}" if model else "无效"
                speed = "无效" if isnan(frame.dq[i]) else f"{frame.dq[i]:.3f}"
                torque = "无效" if isnan(frame.command_torque[i]) else f"{frame.command_torque[i]:.3f}"
            table.item(i, 2).setText(angle)
            table.item(i, 6).setText(speed)
            table.item(i, 7).setText(torque)
            table.item(i, 8).setText(f"{estimate.values[i]:.3f}" if estimate is not None else "—")

    def close_device(self):
        return self.worker.submit("close")

    def closeEvent(self, event):
        if self.worker is not None:
            event.ignore()
            if self.close_device():
                self.closing_window = True
        else:
            if self.udp:
                self.close_udp()
            super().closeEvent(event)


def main():
    sys.setswitchinterval(PYTHON_SWITCH_INTERVAL_S)
    app = QtWidgets.QApplication(sys.argv)
    try:
        window = MainWindow()
    except (OSError, ValueError) as error:
        QtWidgets.QMessageBox.critical(None, "主端启动失败", str(error))
        return 1
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
