"""独立标定工作线程，复用主端的 CAN FD 使能、周期确认和模式交接。"""

from dmarm.canfd.CanWorker import JOINTS, CanWorker
from dmarm.control.Robot_UR import Robot_UR
from .capture import capture_gravity


class CalibrationWorker(CanWorker):
    managed_nodes = JOINTS
    managed_name = "六轴"

    def __init__(self, bus, arm_model, gravity_gain, settings, queued_cycles):
        self.settings = settings
        self.arm_model = arm_model
        self.gravity_data = arm_model.model.createData()
        self.gravity_gain = gravity_gain
        self.drive = None
        super().__init__(bus, False, settings.pv_speed, 0.1, queued_cycles=queued_cycles,
                         force_feedback_max_age=bus.command_max_age, friction=None, limits_warning=None)

    @staticmethod
    def can_start_pv(state):
        return (state.opened and not state.streaming and state.coherent and not state.faulted
                and not state.uncertain and (state.verified.issuperset(JOINTS) or state.owned.issuperset(JOINTS)))

    def dispatch(self, action, nodes):
        if action == "gravity_scan":
            capture_gravity(self, *nodes)
        elif action == "enable":
            if not self.can_start_pv(self.state):
                self.report("启动 PV 持位前须完成六轴模式及使能状态回读")
                return
            switching = tuple(n for n in JOINTS if self.bus.motors[n].mode != 2)
            if self.owned:
                self.change_running_mode(switching, 2)
            else:
                if switching:
                    self.switch_mode(2, switching)
                self.enable(JOINTS)
            # 从失能启动及接管已使能设备时，均在启动周期的状态回读中重新锁存六轴实测角。
            self.targets.clear()
            self.start_cycles()
            self.cycle()
            self.report("六轴已在实测位置 PV 持位，可以采集")
        else:
            super().dispatch(action, nodes)

    def can_close(self):
        with self.cv:
            return not (self.owned or self.uncertain or self.streaming or self.current or self.pending)

    def cycle(self, *, include_friction=False):
        """被测轴只叠加 CAD 前馈和往返跟踪力矩；逐拍核对指令及被测轴回包。"""
        sampled_at = self.refresh_cycle_feedback()
        drive = self.drive
        motor = self.bus.motors[drive.node] if drive is not None else None
        measuring = motor is not None and motor.mode == 1
        if measuring:
            angles = Robot_UR.motor2dh([self.bus.motors[n].feedback.position for n in JOINTS])
            gravity = self.arm_model.motor_gravity(angles, self.gravity_data)[drive.i] * self.gravity_gain[drive.i]
            torque = drive.motor_torque(motor.feedback, motor.feedback_at, gravity)
            self.targets[drive.node] = motor.command_id, motor.encode_mit(0, 0, torque, 0, 0)
        self.transmit_cycle(sampled_at, sampled_at + self.bus.command_max_age, wait_applied=bool(self.current))
        if measuring:
            # 首拍和末拍也检查。用该轴回包的时刻取参考角，发现超差后直接进入 PV 交接。
            target = drive.reference(motor.feedback_at - drive.started)[0]
            drive.check_feedback(motor.feedback, target)
