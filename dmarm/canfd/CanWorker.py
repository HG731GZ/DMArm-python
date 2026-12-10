"""主端控制线程，计算最新指令并用 CAN 进程确认的反馈发布状态。"""

from collections import deque
from dataclasses import dataclass, replace
from enum import Enum
from math import degrees, isfinite
from threading import Condition, Thread
from time import monotonic, perf_counter

from dmarm.control.ArmController import PredictionObservation
from dmarm.control.HybridFeedback import ReplayObservation
from dmarm.control.Robot_UR import Robot_UR
from dmarm.control.FrictionCompensation import FrictionDecision
from dmarm.control.FrictionTuningLog import FrictionTuningSample
from .CanProcess import CanProcessLost
from .DMMotor import MODE_NAMES, Read
from .FeedbackEnergy import EnergyObservation, FeedbackPort
from .USBCANFD import JointOverspeed, OperationInterrupted
from .zlgcan import ZlgError

JOINTS = tuple(range(1, 7))
ALL = (*JOINTS, 7)
READ_ORDER = (7, *JOINTS)  # 先探测可拆示教器，再取得新鲜的六轴反馈。
PRIORITY = {"stop": 1, "disable": 2, "disable_all": 3, "close": 4}


class ForceMode(Enum):
    IMPEDANCE = "阻抗力反馈"
    REPLAY = "混合力反馈"


@dataclass(frozen=True)
class JointSample:
    feedback: tuple
    times: tuple

    @property
    def sampled_at(self):
        return max(self.times)

    @property
    def oldest_at(self):
        return min(self.times)


@dataclass(frozen=True)
class Snapshot:
    opened: bool
    pendant_connected: bool
    busy: bool
    first_read: bool
    active_nodes: frozenset
    verified: frozenset
    owned: frozenset
    uncertain: frozenset
    streaming: bool
    gravity: bool
    force_mode: ForceMode | None
    filtered_velocity_error: tuple[float, ...] | None
    local_damping_torque: tuple[float, ...] | None
    force_prediction_enabled: bool
    force_prediction_weight: tuple[float, ...] | None
    prediction: PredictionObservation | None
    hybrid: ReplayObservation | None
    energy: EnergyObservation | None
    joint_sample_at: float
    command_until: float
    commands: tuple
    tracking: bool
    coherent: bool
    faulted: bool
    motors: tuple
    message: str
    tx: int
    rx: int
    failed: int
    cycles: int
    hz: float
    joint_feedback_at: float
    tool_feedback_at: float
    remote_action: str
    tuning_axis: int | None
    tuning_friction_nm: float
    tuning_stiction_gain: float

    @property
    def can_tune(self):
        return (self.opened and self.streaming and self.coherent and not self.uncertain
                and not self.faulted and self.owned.issuperset(JOINTS))

    @property
    def feedback_at(self):
        if self.motors[6][1] is None:
            return self.joint_feedback_at
        return min(self.joint_feedback_at, self.tool_feedback_at)

    def with_fresh_tool_feedback(self, timeout):
        """界面、UDP 和日志都只使用当前有效的示教器测量。"""
        mode, fb = self.motors[6]
        if fb is not None and (7 not in self.active_nodes or perf_counter() - self.tool_feedback_at > timeout):
            return replace(self, motors=(*self.motors[:6], (mode, None)))
        return self


class CanWorker(Thread):
    managed_nodes = ALL
    managed_name = "六轴和夹钳"

    def __init__(self, bus, listen_only, speed_limit, pose_period, *, queued_cycles, force_feedback_max_age, friction,
                 limits_warning, friction_log=None, feedback_energy_limit_enabled=True,
                 force_requires_slave_follow=True, controller=None, slave_link=None):
        super().__init__(name="DMArm-Control")
        self.bus = bus
        self.limits_warning = limits_warning
        self.controller = controller
        self.friction = friction
        self.friction_log = friction_log
        self.tuning_axis = None
        if not isfinite(force_feedback_max_age) or force_feedback_max_age <= 0:
            raise ValueError("力反馈六轴采样时限须为正的有限秒数")
        self.force_feedback_max_age = force_feedback_max_age
        self.feedback_energy_limit_enabled = feedback_energy_limit_enabled
        self.remote_link = None
        self.remote_action = ""
        self.remote_frame = None
        self.slave_link = slave_link
        self.velocity_stream = None
        self.prediction_stream = None
        self.force_requires_slave_follow = force_requires_slave_follow
        self.clear_force_feedback()
        self.force_output_pending = False
        self.hybrid = None
        self.commands = {}
        self.joint_sample = None
        self.listen_only = listen_only
        self.tracking = False
        self.pose_period = pose_period
        self.queued_cycles = queued_cycles
        self.speed_limit = speed_limit
        self.cv = Condition()
        self.pending = None
        self.current = "open"
        self.events = deque(maxlen=250)
        self.first_read = False
        self.verified = set()
        self.owned = set()
        self.uncertain = set()
        self.streaming = False
        self.coherent = True
        self.targets = {}
        self.next_monitor = 0.0
        self.message = "正在打开设备"
        self.done = False
        self.faulted = False
        self.publish()

    @property
    def active_nodes(self):
        return self.managed_nodes if self.bus.tool_present else JOINTS

    @property
    def pendant_connected(self):
        tool = self.bus.motors[7]
        if self.listen_only:
            return tool.feedback is not None and perf_counter() - tool.feedback_at <= self.bus.timeout
        return self.bus.tool_present and (tool.mode is not None or tool.feedback_at > 0)

    @property
    def active_owned(self):
        return self.owned.intersection(self.active_nodes)

    @property
    def active_uncertain(self):
        return self.uncertain.intersection(self.active_nodes)

    def publish(self):
        if not self.streaming:
            self.observe_idle_velocities()
        with self.cv:
            # 滤波器会原地更新数组，发布快照时复制六轴数值供异步记录。
            velocity_error = self.controller.filtered_velocity_error if self.controller is not None else None
            local_damping = self.controller.local_damping_torque if self.controller is not None else None
            tuning_motion = self.friction.motion[self.tuning_axis - 1] if self.tuning_axis else None
            active = frozenset(self.active_nodes)
            self.state = Snapshot(
                self.bus.started, self.pendant_connected, bool(self.current or self.pending), self.first_read,
                active, active & self.verified, active & self.owned, active & self.uncertain,
                self.streaming, bool(self.controller and self.controller.gravity_on),
                self.force_mode,
                tuple(velocity_error) if velocity_error is not None else None,
                tuple(local_damping) if local_damping is not None else None,
                bool(self.controller and self.controller.force_prediction_enabled),
                tuple(self.controller.force_prediction_weight) if self.controller else None,
                self.controller.prediction_observation if self.controller else None,
                self.hybrid, self.bus.energy_observation if self.streaming and self.bus.applied else None,
                self.joint_sample.oldest_at if self.joint_sample else 0.0,
                self.bus.confirmed.expires_at if self.bus.applied else 0.0,
                tuple(self.commands.get(n) for n in JOINTS), self.tracking, self.coherent, self.faulted,
                tuple((m.mode_text, m.feedback) for m in self.bus.motors.values()),
                self.message, self.bus.tx, self.bus.rx, self.bus.failed, self.bus.cycles,
                self.bus.hz if self.streaming else 0.0,
                min(self.bus.motors[n].feedback_at for n in JOINTS), self.bus.motors[7].feedback_at, self.remote_action,
                self.tuning_axis, self.friction.joint_torques[self.tuning_axis - 1] if self.tuning_axis else 0.0,
                tuning_motion.stiction_gain if tuning_motion is not None else 0.0,
            )

    def snapshot(self):
        with self.cv:
            messages = tuple(self.events)
            self.events.clear()
            state = replace(self.state, busy=bool(self.current or self.pending))
        return state.with_fresh_tool_feedback(self.bus.timeout), messages

    def latest_state(self):
        state = self.state
        if not state.streaming or not state.command_until:
            return state.with_fresh_tool_feedback(self.bus.timeout)
        latest = self.bus.latest_motion(state.cycles)
        if latest is not None:
            command, cycles, hz, tx, rx, failed, tool_present, records, energy = latest
            motors = tuple((MODE_NAMES.get(mode, "—"), fb) for mode, fb, _ in records)
            active = state.active_nodes if tool_present else frozenset(JOINTS)
            if all(state.motors[n - 1][0] == motors[n - 1][0] for n in active):
                commands = list(state.commands)
                for node, mode, (_, data) in command.targets:
                    if node in JOINTS:
                        commands[node - 1] = (energy.motor_torques[node - 1] if energy is not None and not energy.shadow
                                              else self.bus.motors[node].joint_command_value(mode, data))
                joint_stamp = min(r[2] for r in records[:6])
                state = replace(state, cycles=cycles, hz=hz, tx=tx, rx=rx, failed=failed, motors=motors,
                                active_nodes=active, pendant_connected=state.pendant_connected and tool_present,
                                owned=state.owned & active, commands=tuple(commands), energy=energy,
                                joint_feedback_at=joint_stamp,
                                tool_feedback_at=records[6][2], joint_sample_at=joint_stamp,
                                command_until=command.expires_at)
        return state.with_fresh_tool_feedback(self.bus.timeout) if perf_counter() < state.command_until else None

    def log(self, message):
        with self.cv:
            self.events.append(message)

    def report(self, message):
        self.message = message
        self.log(message)

    def submit(self, action, nodes=()):
        with self.cv:
            if self.done or (action == "close" and not self.can_close()):
                return False
            priority = PRIORITY.get(action, 0)
            if self.pending and priority <= PRIORITY.get(self.pending[0], 0):
                return False
            if self.current and priority <= PRIORITY.get(self.current, 0):
                return False
            self.pending = (action, tuple(nodes))
            if priority:
                self.bus.interrupt()
            self.cv.notify()
            return True

    def can_close(self):
        """查询可以中断，周期启停、换模和使失能操作须先完成。"""
        with self.cv:
            return (not self.streaming and self.current in (None, "open", "read", "first", "pose_on")
                    and (self.pending is None or self.pending[0] == "read"))

    def checkpoint(self):
        with self.cv:
            if self.pending and PRIORITY.get(self.pending[0], 0) > PRIORITY.get(self.current, 0):
                raise OperationInterrupted()

    def mode(self, node, check=None, *, optional_tool=False):
        return self.bus.read_mode(node, check or self.checkpoint, self.log, optional_tool=optional_tool)

    def status(self, node, check=None, verbose=True, *, optional_tool=False):
        return self.bus.read(node, Read.STATUS, check or self.checkpoint, self.log if verbose else None,
                             optional_tool=optional_tool)

    def special(self, node, code, check=None):
        self.bus.special(node, code, check or self.checkpoint, self.log)

    def require_off(self, node):
        return self.bus.require_off(node, self.checkpoint, self.log)

    def disable(self, nodes):
        """即使某轴失联，也给其余目标逐台发失能。仅状态回读 0 才销账。"""
        self.streaming = False
        self.set_tuning_axis(None)
        self.clear_force_feedback()
        self.invalidate_sample()
        self.targets.clear()
        self.clear_remote()
        self.commands.clear()
        if self.controller:
            self.controller.gravity_on = False
        result = self.bus.request("disable", (set(nodes), self.coherent), self.log)
        self.verified.difference_update(result.nodes)
        self.verified.update(result.verified)
        self.owned.difference_update(result.nodes - result.uncertain)
        self.uncertain.difference_update(result.nodes)
        self.uncertain.update(result.uncertain)
        if self.active_uncertain:
            self.report(f"失能未确认 {sorted(self.uncertain)}；请支撑并物理停机")
            return False
        self.force_output_pending = False
        if result.queue_error:
            self.report(f"失能已回读；清发送队列失败：{result.queue_error}")
            self.faulted = True
            return False
        message = f"失能已确认 {sorted(result.nodes - result.uncertain)}"
        if 7 in self.uncertain:
            message += "；末端示教器离线，夹钳失能未确认"
        self.report(message)
        return True

    def clear_motor_command(self, node):
        self.targets[node] = self.bus.motors[node].empty_target()
        self.commands[node] = 0.0

    def enable(self, nodes):
        if self.active_owned or self.active_uncertain or not self.coherent or not set(nodes) <= self.verified:
            raise ZlgError("请先完成目标轴失能确认和模式核对")
        if 7 in nodes:
            fb = self.status(7, optional_tool=True)
            if fb is None:
                nodes = tuple(n for n in nodes if n != 7)
            elif fb.status != 0:
                raise ZlgError(f"ID 7 回读 {fb.status_text}，使能前须确认失能")
        # 单电机调参后，先核对全部目标的模式和量程，再给第一台发使能。
        for node in nodes:
            mode = self.bus.motors[node].mode
            if mode not in (1, 2) and not (node == 7 and mode == 4):
                raise ZlgError(f"ID {node} 的当前模式不支持主端控制，请先切换模式")
            self.bus.read_limits(node, self.checkpoint)
        for node in nodes:
            self.special(node, 0xFB)
            self.clear_motor_command(node)
            self.owned.add(node)
            self.verified.discard(node)
            self.special(node, 0xFC)
            fb = self.status(node)
            if fb.status != 1:
                raise ZlgError(f"ID {node} 使能未确认")
            if node in JOINTS and self.bus.motors[node].mode == 2:
                # 调参结束后电机留在 PV，再次使能时从当前实测位置持位。
                self.set_positions({node: fb.position})
        self.report(f"使能已回读 {sorted(self.active_owned)}")

    def switch_mode(self, value, nodes=JOINTS):
        if self.active_owned or self.active_uncertain or not set(nodes) <= self.verified:
            raise ZlgError("切换模式前请先确认所选节点均已失能")
        for node in nodes:
            self.require_off(node)
        self.write_modes(value, nodes)
        self.report(f"节点 {list(nodes)} 已回读 {self.bus.motors[nodes[0]].mode_text}")

    def write_modes(self, value, nodes):
        self.clear_force_feedback()
        self.invalidate_sample()
        # 寄存器写入与回读是额外批次；分频发送的夹钳只在到期的控制轮中加入。
        continuing = {n: target for n, target in self.targets.items()
                      if self.streaming and n in JOINTS and n not in nodes}
        self.coherent = False
        self.bus.request("modes", (value, tuple(nodes), continuing), self.log)
        self.coherent = True

    def start_cycles(self):
        owned = self.active_owned
        if not owned or self.active_uncertain or not self.coherent:
            raise ZlgError("周期发送需要已确认使能的目标轴")
        self.invalidate_sample()
        if 7 not in owned:
            self.targets.pop(7, None)
        for node in READ_ORDER:
            if node not in owned:
                continue
            fb = self.status(node, optional_tool=node == 7)
            if fb is None:
                self.targets.pop(node, None)
                continue
            if fb.status != 1:
                raise ZlgError(f"ID {node} 状态为 {fb.status_text}")
            if node not in self.targets:
                motor = self.bus.motors[node]
                if motor.mode == 2:
                    self.set_positions({node: fb.position})
                else:
                    self.clear_motor_command(node)
        self.bus.request("start", (self.queued_cycles, tuple(self.targets)))
        self.joint_feedback = {n: Read.STATUS for n in JOINTS if n in self.targets}
        self.streaming = True
        mode = "队列发送" if self.queued_cycles else "直接批发"
        self.report(f"周期发送 {sorted(self.targets)} · {mode}")

    def invalidate_sample(self):
        self.hybrid = None
        self.joint_sample = None
        if self.friction is not None:
            self.friction.reset()
        self.reset_velocity_filter()

    def confirm_cycle(self, expected):
        self.check_enabled_feedback(expected)
        energy = self.bus.energy_observation
        for node, mode, (_, data) in self.bus.confirmed.targets:
            if node in self.joint_feedback:
                self.commands[node] = (energy.motor_torques[node - 1] if energy is not None and not energy.shadow
                                       else self.bus.motors[node].joint_command_value(mode, data))
        self.update_joint_sample()

    def update_joint_sample(self):
        if len(self.joint_feedback) == len(JOINTS):
            self.joint_sample = JointSample(tuple(self.bus.motors[n].feedback for n in JOINTS),
                                            tuple(self.bus.motors[n].feedback_at for n in JOINTS))

    def refresh_cycle_feedback(self):
        if self.bus.refresh_latest():
            self.confirm_cycle(self.joint_feedback)
        return min(self.bus.motors[n].feedback_at for n in (self.joint_feedback or self.targets))

    def transmit_cycle(self, sampled_at, expires_at, wait_applied, port=None):
        self.checkpoint()
        has_tool = self.bus.cycle(self.targets, sampled_at, expires_at, wait_applied, port)
        self.confirm_cycle(self.targets if has_tool else self.joint_feedback)

    def prepare_feedback_port(self, compensation, force_torque, estimate, sampled_at):
        """两份指令采用相同的补偿和总限幅。关反馈时只把候选码交给影子端口。"""
        ctl, motors = self.controller, self.bus.motors
        shadow = force_torque is None
        if shadow and (self.hybrid is None or not self.owned.issuperset(JOINTS)
                       or any(motors[n].mode != 1 for n in JOINTS)):
            return None, None
        hybrid_port = shadow or self.force_mode is ForceMode.REPLAY
        valid_until = sampled_at + self.force_feedback_max_age
        if hybrid_port:
            valid_until = min(valid_until, estimate.input_at + self.force_feedback_max_age)
        base_codes = tuple(motors[n].torque_code(compensation[n - 1]) for n in JOINTS)
        candidate = compensation + (self.hybrid.torque / Robot_UR.ratio if shadow else force_torque)
        codes = tuple(motors[n].feedback_target_code(base, total, limit)
                      for n, base, total, limit in zip(JOINTS, base_codes, candidate, ctl.force_limit))
        port = FeedbackPort(base_codes, ctl.feedback_energy_capacity, estimate.tick_us if hybrid_port else 0,
                            valid_until, codes if shadow else None, limit_enabled=self.feedback_energy_limit_enabled)
        return port, codes

    def cycle(self, *, include_friction=True):
        ctl = self.controller
        motors = self.bus.motors
        tuning_sample = None
        sampled_at = self.refresh_cycle_feedback()
        if self.remote_action:
            self.update_remote()
        link = self.slave_link
        frame, estimate = self.force_feedback_sample(link)
        self.hybrid = None
        if ctl is not None:
            self.update_velocity_observation(link, frame, self.joint_sample, self.force_feedback_max_age)
            if (estimate is not None and self.joint_sample is not None and self.slave_allows_force_feedback(frame)
                    and (not ctl.force_prediction_enabled or ctl.prediction_observation is not None)
                    and perf_counter() - self.joint_sample.oldest_at <= self.force_feedback_max_age):
                self.hybrid = ctl.hybrid_feedback(estimate, self.joint_sample.feedback)
        force_torque = self.force_feedback_torque(link, frame, estimate)
        port = None
        if ctl and ctl.gravity_on and any(motors[n].mode == 1 for n in JOINTS):
            feedback = tuple(motors[n].feedback for n in JOINTS)
            torques = ctl.gravity_commands(feedback, self.pendant_connected)
            settings = self.friction.settings
            friction_enabled = settings.enabled if self.tuning_axis is None else settings.tuning_enabled
            if include_friction and friction_enabled:
                torques += self.friction.motor_torques(motors, self.tuning_axis, force_torque=force_torque)
            else:
                self.friction.reset()
            port, feedback_codes = self.prepare_feedback_port(torques, force_torque, estimate, sampled_at)
            if force_torque is not None:
                torques += force_torque
            for node in JOINTS:
                motor = motors[node]
                if motor.mode == 1:
                    torque = max(-motor.output_limit, min(motor.output_limit, torques[node - 1]))
                    payload = motor.encode_mit(0, 0, torque, 0, 0)
                    if force_torque is not None:
                        payload = motor.with_torque_code(payload, feedback_codes[node - 1])
                    self.targets[node] = motor.command_id, payload
            node = self.tuning_axis
            if node is not None and self.friction_log is not None and motors[node].mode == 1:
                index = node - 1
                decision = self.friction.tuning_decision
                if decision is None:
                    reason = "调参开关关闭" if include_friction else "交接或停止撤力"
                    decision = FrictionDecision(settings.axes[index], "", reason)
                # 下一次收发会覆盖电机反馈，在这里配对本拍输入、判定和已编码的目标。
                tuning_sample = FrictionTuningSample(
                    node, self.bus.cycles, feedback[index], friction_enabled, decision,
                    self.friction.joint_torques[index], torques[index],
                    motors[node].joint_command_value(1, self.targets[node][1]))
        expires_at = sampled_at + self.bus.command_max_age
        if force_torque is not None:
            expires_at = min(expires_at, port.valid_until)
        remote = frame if force_torque is not None else self.remote_frame
        if remote is not None and (force_torque is not None or self.remote_action == "follow"):
            remote_link = self.force_link if force_torque is not None else self.remote_link
            expires_at = min(expires_at, remote.received + remote_link.timeout)
        wait_applied = bool(self.current or (self.force_output_pending and force_torque is None))
        if force_torque is not None:
            self.force_output_pending = True
        self.transmit_cycle(sampled_at, expires_at, wait_applied, port)
        self.force_output_pending = force_torque is not None
        if tuning_sample is not None:
            self.friction_log.record(tuning_sample, self.bus.submitted, self.bus.applied)

    def check_enabled_feedback(self, nodes):
        for node in nodes:
            fb = self.bus.motors[node].feedback
            if fb.status != 1:
                raise ZlgError(f"ID {node} 反馈退出使能：{fb.status_text}")

    def stop(self):
        self.clear_force_feedback()
        remote = bool(self.remote_action)
        if remote:
            self.hold_remote("停止发送")
        has_mit = any(self.bus.motors[n].mode == 1 for n in JOINTS)
        if self.streaming and (self.force_output_pending or remote or has_mit or not self.bus.applied):
            # 换模回读后的首批持位目标也要确认；末帧撤去摩擦助力和力反馈。
            self.cycle(include_friction=False)
        self.bus.request("stop")
        self.streaming = False
        self.set_tuning_axis(None)
        self.invalidate_sample()
        self.report("周期发送已停止，发送队列已清空")

    def change_running_mode(self, nodes, value, *, include_friction=True):
        """在使能状态下交接，PV 锁存原始电机角，MIT 首帧沿用当前补偿。"""
        if not nodes:
            return
        self.clear_force_feedback()
        if self.streaming:
            self.cycle(include_friction=include_friction)
        else:
            for n in nodes:
                self.status(n)
            self.check_enabled_feedback(nodes)
        feedback = {n: self.bus.motors[n].feedback for n in nodes}
        self.change_mode_from_feedback(value, feedback, include_friction=include_friction)

    def change_mode_from_feedback(self, value, feedback, *, include_friction=True):
        """用已取得的反馈直接交接模式，等新模式首帧确认。"""
        self.write_modes(value, tuple(feedback))
        for n, fb in feedback.items():
            motor = self.bus.motors[n]
            if value == 2:
                self.targets[n] = motor.command_id, motor.encode_pv(fb.position, self.speed_limit)
                self.commands[n] = fb.position
            else:
                self.clear_motor_command(n)
        if not self.streaming:
            return
        # 新模式的首个控制周期按最新反馈填入已开启的 MIT 重力矩。
        self.cycle(include_friction=include_friction)
        angle_change, node = max((abs(self.bus.motors[n].feedback.position - fb.position), n)
                                 for n, fb in feedback.items())
        self.log(f"换模前末帧至新模式首帧，最大原始角差 J{node} {degrees(angle_change):.3f}°")

    def hold_other_axes(self, node, *, latch_pv):
        """锁住所选轴以外的关节。传入 None 时六轴均持位。"""
        motors = self.bus.motors
        self.clear_remote()
        self.clear_force_feedback()
        if self.bus.refresh_latest():
            self.confirm_cycle(self.joint_feedback)
        if latch_pv:
            # 刚进入时，已有 PV 轴也要撤去预设位或遥操作目标，锁存实测位置。
            self.set_positions({n: motors[n].feedback.position for n in JOINTS if motors[n].mode == 2})
        locking = tuple(n for n in JOINTS if n != node and motors[n].mode != 2)
        if locking:
            self.change_running_mode(locking, 2, include_friction=False)
        else:
            self.cycle(include_friction=False)

    def set_tuning_axis(self, node):
        if self.tuning_axis is not None and self.friction_log is not None:
            self.friction_log.end_session()
        self.tuning_axis = node

    def select_tuning_axis(self, node):
        """先确认其余轴原位 PV 持位，再将所选轴交给 MIT；结束时锁住最后一轴。"""
        if not self.state.can_tune:
            self.report("摩擦调参需要六轴已使能并开始周期发送")
            return
        if node is not None and node not in JOINTS:
            raise ValueError("摩擦调参只支持 J1～J6")
        self.hold_other_axes(node, latch_pv=self.tuning_axis is None)
        self.set_tuning_axis(node)
        self.friction.settings.tuning_enabled = node is not None
        if node is not None:
            # 其余五轴已确认持位，从所选轴的首个 MIT 周期起开启该轴补偿。
            self.controller.gravity_on = True
            if self.bus.motors[node].mode == 1:
                self.cycle()
            else:
                self.change_running_mode((node,), 1)
        self.report(f"J{node} 摩擦调参中，其余五轴 PV 持位" if node else "摩擦调参结束，六轴均已 PV 持位")

    def local_control(self, action, args):
        ctl = self.controller
        motors = self.bus.motors
        if self.active_uncertain or self.faulted or not self.coherent:
            raise ZlgError("当前通道状态禁止本地控制")
        if action in ("lock", "unlock"):
            node, = args
            previous = 1 if action == "lock" else 2
            if node not in JOINTS or node not in self.owned or motors[node].mode != previous:
                raise ZlgError("当前关节状态不允许此锁定操作")
            self.change_running_mode((node,), 2 if action == "lock" else 1)
            self.report(f"J{node} 锁定目标已设为实测位置" if action == "lock" else f"J{node} 已释放到 MIT")
            return
        if not self.streaming or not set(JOINTS) <= self.owned:
            raise ZlgError("需要六关节均已使能并周期反馈")
        if action in ("gravity_on", "gravity_off"):
            ctl.gravity_on = action == "gravity_on"
            if not ctl.gravity_on:
                self.clear_force_feedback()
                self.friction.reset()
                for n in JOINTS:
                    if motors[n].mode == 1:
                        self.clear_motor_command(n)
                self.cycle(include_friction=False)
            self.report("MIT 重力补偿已开启" if ctl.gravity_on else "MIT 重力补偿已关闭")
            return
        positions = ctl.motor_home(motors)
        ctl.gravity_on = True
        switching = tuple(n for n in JOINTS if motors[n].mode != 2)
        if switching:
            self.write_modes(2, switching)
        self.set_positions(positions)
        self.report(f"已设置六轴 PV 预设目标，限速 {self.speed_limit:g} rad/s")

    def set_positions(self, positions):
        for n, pos in positions.items():
            motor = self.bus.motors[n]
            self.targets[n] = motor.command_id, motor.encode_pv(pos, self.speed_limit)
            self.commands[n] = pos

    def clear_remote(self):
        self.remote_link = self.remote_frame = None
        self.remote_action = ""

    def clear_force_feedback(self, reason=None):
        if reason is not None:
            self.report(f"{reason}，{self.force_mode.value}已关闭")
        self.force_mode = self.force_link = self.force_segment = None

    def reset_velocity_filter(self):
        self.velocity_stream = None
        self.prediction_stream = None
        if self.controller is not None:
            self.controller.reset_velocity_filter()

    def update_velocity_observation(self, link, frame, sample, max_dt):
        if frame is None or sample is None or perf_counter() - sample.oldest_at > max_dt:
            self.reset_velocity_filter()
            return
        # 不同 UDP 连接的段编号会重复。换连接或断流恢复时，首拍重新取实测速度差。
        stream = (link, frame.generation)
        if stream != self.velocity_stream:
            self.controller.reset_velocity_filter()
            self.velocity_stream = stream
        self.controller.update_velocity_error(sample.feedback, frame.dq, sample.sampled_at, max_dt)
        if self.controller.force_prediction_enabled:
            session, commands = link.history
            if not self.slave_allows_force_feedback(frame) or not commands or frame.received < commands[0].sent_at:
                self.controller.reset_prediction()
                self.prediction_stream = None
                return
            prediction_stream = (link, frame.generation, session)
            if prediction_stream != self.prediction_stream:
                self.controller.reset_prediction()
                self.prediction_stream = prediction_stream
            self.controller.update_prediction(sample.feedback, frame, commands, sample.sampled_at, max_dt)

    def observe_idle_velocities(self):
        """只听、读取状态及失能姿态采样时，用已有回包更新速度差，不额外发送查询。"""
        if self.controller is None:
            return
        link = self.slave_link
        frame = link.fresh() if link is not None else None
        sample = None
        if frame is not None and self.bus.started and self.coherent and not self.faulted:
            motors = self.bus.motors
            feedback = tuple(motors[n].feedback for n in JOINTS)
            if all(fb is not None for fb in feedback):
                sample = JointSample(feedback, tuple(motors[n].feedback_at for n in JOINTS))
        self.update_velocity_observation(link, frame, sample, self.bus.timeout)

    def slave_allows_force_feedback(self, frame):
        return not self.force_requires_slave_follow or (frame is not None and frame.teleop_state != 0)

    def force_feedback_sample(self, link):
        """为控制和按钮取同段的运动帧和外力矩，按回放所用源采样的时间判断新鲜度。"""
        if link is None:
            return None, None
        frame, estimate, _ = link.feedback_sample()
        if estimate is not None and perf_counter() < estimate.input_at + self.force_feedback_max_age:
            return frame, estimate
        return (frame if frame is not None and frame.has_motion else None), None

    def can_reflect_force(self, state, mode, frame, estimate):
        if frame is None or not self.slave_allows_force_feedback(frame):
            return False
        if state.force_prediction_enabled and state.prediction is None:
            return False
        source_ready = mode is not ForceMode.REPLAY or estimate is not None
        return (source_ready and state.opened and state.streaming and state.gravity and state.coherent
                and not state.uncertain and not state.faulted
                and state.joint_sample_at > 0 and perf_counter() - state.joint_sample_at <= self.force_feedback_max_age
                and any(self.controller.force_limit)
                and all(n in state.owned and motor_mode == "MIT" for n, (motor_mode, _) in zip(JOINTS, state.motors)))

    def start_force_feedback(self, link, mode=ForceMode.IMPEDANCE):
        frame, estimate = self.force_feedback_sample(link)
        if frame is not None and not self.slave_allows_force_feedback(frame):
            self.report(f"从端未开启跟随，无法开启{mode.value}")
            return
        if link is not self.slave_link or not self.can_reflect_force(self.state, mode, frame, estimate):
            source = "有效的从端外力矩估计" if mode is ForceMode.REPLAY else "新鲜的从端运动反馈"
            if self.controller is not None and self.controller.force_prediction_enabled:
                source += "及已就绪的自由空间预测"
            self.report(f"开启{mode.value}需要六轴 MIT 使能、重力补偿、新鲜主端反馈及{source}")
            return
        link.watch_overspeed(self.bus.latest.overspeed_generation)
        self.force_mode = mode
        self.force_link = link
        self.force_segment = estimate.segment if mode is ForceMode.REPLAY else frame.generation
        # 首批受限指令经 CAN 确认后再报告开启。
        self.cycle()
        if self.force_mode is None:
            return
        name = mode.value
        if mode is ForceMode.IMPEDANCE and self.controller.force_prediction_enabled:
            name = "自由空间预测补偿力反馈"
        self.report(f"{name}已开启")

    def force_feedback_torque(self, link, frame, estimate):
        """每拍按所选模式输出电机侧力矩，所用反馈失效时撤力并关闭该模式。"""
        if self.force_mode is None:
            return None
        sample = self.joint_sample
        if link is not self.force_link or frame is None:
            self.clear_force_feedback("从端关节反馈中断")
        elif not self.slave_allows_force_feedback(frame):
            self.clear_force_feedback("从端已退出跟随")
        elif sample is None or perf_counter() - sample.oldest_at > self.force_feedback_max_age:
            self.clear_force_feedback("主端六轴反馈缺失或已过期")
        elif self.controller.force_prediction_enabled and self.controller.prediction_observation is None:
            self.clear_force_feedback("主端发布已结束或预测会话未就绪")
        elif self.force_mode is ForceMode.REPLAY:
            if self.hybrid is not None and estimate.segment == self.force_segment:
                return self.hybrid.torque / Robot_UR.ratio
            self.clear_force_feedback("从端外力矩估计中断或已过期")
        elif frame.generation != self.force_segment:
            self.clear_force_feedback("从端反馈已切换连续段")
        else:
            return self.controller.impedance_torque(sample.feedback, frame.q)
        return None

    def hold_remote(self, reason):
        self.clear_remote()
        self.set_positions({n: self.bus.motors[n].feedback.position for n in JOINTS})
        self.report(f"{reason}，六轴按当前反馈位置持位")

    def start_remote(self, action, link):
        frame = link.fresh()
        if (not frame or not self.streaming or self.active_uncertain or self.faulted or not self.coherent
                or not set(JOINTS) <= self.owned):
            self.report("遥操作需要新鲜从端状态及已使能六轴的周期反馈")
            return
        self.controller.gravity_on = True
        switching = tuple(n for n in JOINTS if self.bus.motors[n].mode != 2)
        if switching:
            self.change_running_mode(switching, 2)
            latest = link.fresh()
            if not latest or latest.generation != frame.generation:
                self.hold_remote("切换 PV 期间从端断流")
                return
            frame = latest
        self.remote_link, self.remote_frame, self.remote_action = link, frame, action
        self.set_positions(self.controller.motor_targets(frame.q))
        self.report("主端持续跟随从端" if action == "follow" else "主端已锁存一次同步目标")

    def update_remote(self):
        frame = self.remote_link.fresh()
        if not frame or frame.generation != self.remote_frame.generation:
            self.hold_remote("从端断流或已断开")
        elif self.remote_action == "follow" and frame is not self.remote_frame:
            self.set_positions(self.controller.motor_targets(frame.q))
            self.remote_frame = frame

    def set_zero(self, node):
        if (self.streaming or self.tracking or self.faulted or self.active_uncertain or not self.coherent
                or node not in JOINTS or node not in (self.owned | self.verified)):
            self.report("请停止周期收发，并选择已读取状态的关节设零")
            return
        self.invalidate_sample()
        motor = self.bus.motors[node]
        target = motor.empty_target()
        # 先替换旧坐标目标，设零之后再向电机发送空指令。
        if node in self.owned:
            self.targets[node] = target
            self.commands[node] = 0.0
        self.special(node, 0xFE)
        self.bus.exchange([target], {node: Read.STATUS}, self.checkpoint, self.log)
        fb = motor.feedback
        if fb.status != int(node in self.owned):
            raise ZlgError(f"J{node} 设零后回读 {fb.status_text}")
        self.report(f"J{node} 设零已应答，回读位置 {fb.position:.4f} rad，{fb.status_text}")

    def dispatch(self, action, nodes):
        if self.tuning_axis is not None and action not in (*PRIORITY, "tune_axis", "tune_end"):
            self.report("请先完成单轴摩擦调参")
            return
        if action in (*PRIORITY, "pose_off"):
            self.tracking = False
        if action == "close":
            try:
                self.bus.close()
            except (ZlgError, OSError) as error:
                self.faulted = True
                self.report(f"关闭设备失败：{error}")
                self.done = self.bus.process is None
                return
            self.invalidate_sample()
            self.targets.clear()
            self.commands.clear()
            self.clear_remote()
            self.clear_force_feedback()
            if self.controller:
                self.controller.gravity_on = False
            self.done = True
            self.report("CAN FD 设备已释放")
            return
        if action == "force_on":
            self.start_force_feedback(*nodes)
            return
        if action == "force_off":
            self.clear_force_feedback()
            if self.streaming and self.force_output_pending:
                self.cycle()
            self.report("力反馈已关闭")
            return
        if self.listen_only or not self.bus.started:
            raise ZlgError("控制操作需要已启动且可发送的通道")
        if action in ("disable", "disable_all"):
            if action == "disable_all":
                # 已使能后才移走的示教器仍须尝试失能，回读失败单独保留。
                nodes = set(self.active_nodes) | (self.owned - self.uncertain)
            self.disable(set(nodes))
            return
        if action == "stop":
            self.stop()
            return
        if action == "tune_axis":
            self.select_tuning_axis(nodes[0])
            return
        if action == "tune_end":
            if self.tuning_axis is not None:
                self.select_tuning_axis(None)
            return
        if action in ("sync", "follow"):
            self.start_remote(action, nodes[0])
            return
        if action == "remote_off":
            if self.remote_action:
                self.hold_remote("人工停止遥操作")
            return
        if self.remote_action and action in ("home", "lock", "unlock", "pv", "mit"):
            self.hold_remote("切换本地控制")
        if action in ("lock", "unlock", "gravity_on", "gravity_off", "home"):
            self.local_control(action, nodes)
            return
        if action in ("mit", "pv") and self.active_owned:
            if self.faulted or self.active_uncertain or not self.coherent or not set(JOINTS) <= self.owned:
                raise ZlgError("当前状态禁止整臂换模")
            value = 1 if action == "mit" else 2
            self.change_running_mode(tuple(n for n in JOINTS if self.bus.motors[n].mode != value), value)
            self.report(f"六轴已切换到 {self.bus.motors[1].mode_text}")
            return
        if action == "zero":
            node, = nodes
            self.set_zero(node)
            return
        if self.active_owned and action != "start":
            raise ZlgError("操作前请先失能")
        if self.faulted or self.active_uncertain or self.streaming:
            raise ZlgError("当前通道状态禁止此操作")
        if action == "pose_off":
            self.report("连续姿态读取已停止")
            return
        if self.tracking:
            raise ZlgError("请先结束连续姿态读取")
        if action == "pose_on":
            if not self.first_read:
                raise ZlgError("请先读取 J1 模式")
            self.sample_pose()
            self.tracking = True
            self.report(f"正在连续读取节点 {list(self.active_nodes)} 的失能姿态")
        elif action == "first":
            self.first_read = False
            self.mode(1)
            self.first_read = True
            self.report("J1 模式已回读")
        elif action == "read":
            self.verified.clear()
            self.first_read = False
            missing = []
            differences = []
            enabled = set()
            scan_nodes = READ_ORDER if 7 in self.managed_nodes else JOINTS
            if 7 not in self.managed_nodes:
                # 六轴调参工具通过示教器应答选择重力模型，只控制六个关节。
                self.mode(7, optional_tool=True)
            for node in scan_nodes:
                try:
                    if self.mode(node, optional_tool=node == 7) is None:
                        self.log("末端示教器未连接，遥操作夹钳发送闭合指令")
                        continue
                    if node == 1:
                        self.first_read = True
                    self.bus.read_limits(node, self.checkpoint)
                    differences.extend(self.bus.motors[node].limit_mismatches())
                    status = self.status(node).status
                    if status == 0:
                        self.verified.add(node)
                        self.owned.discard(node)
                        self.uncertain.discard(node)
                    elif status == 1:
                        enabled.add(node)
                except (ZlgError, OSError) as error:
                    missing.append(str(node))
                    self.log(str(error))
            if differences:
                message = "以下量程与设备回读不一致，本次编解码使用设备回读值。\n" + "\n".join(differences)
                self.log(message)
                if self.limits_warning is not None:
                    self.limits_warning(message)
            name = self.managed_name if 7 in self.active_nodes else "六轴"
            if enabled == set(self.active_nodes) and not self.active_uncertain:
                unsupported = [n for n in self.active_nodes if self.bus.motors[n].mode not in (1, 2)
                               and not (n == 7 and self.bus.motors[n].mode == 4)]
                if unsupported:
                    self.report(f"节点 {unsupported} 的当前模式不支持周期发送")
                else:
                    self.bus.request("adopt", (enabled,))
                    self.owned.update(enabled)
                    self.report(f"{name}均已使能，可直接开始发送")
            else:
                self.report(f"{name}已读取" if not missing else f"待读取节点：{', '.join(missing)}")
        elif action == "enable":
            self.enable(nodes or self.active_nodes)
        elif action in ("mit", "pv"):
            self.switch_mode(1 if action == "mit" else 2)
        elif action in ("tool_mit", "tool_pvt"):
            self.switch_mode(1 if action == "tool_mit" else 4, (7,))
        elif action == "start":
            self.start_cycles()
        elif action == "clear":
            cleared = []
            for node in nodes or self.active_nodes:
                if self.mode(node, optional_tool=node == 7) is None:
                    continue
                if self.status(node).status == 1:
                    raise ZlgError(f"ID {node} 清错前须失能")
                self.special(node, 0xFB)
                fb = self.require_off(node)
                self.log(f"ID {node} 清错后回读 {fb.status_text}，位置 {fb.position:.4f} rad")
                cleared.append(node)
            self.report(f"清错已应答 {cleared}")

    def sample_pose(self):
        self.bus.request("pose", (self.active_nodes,))
        for node in self.active_nodes:
            fb = self.bus.motors[node].feedback
            if node == 7 and fb is None:
                continue
            if fb.status != 0:
                raise ZlgError(f"ID {node} 回读 {fb.status_text}，结束姿态读取")
        self.next_monitor = monotonic() + self.pose_period

    def connection_lost(self, error):
        self.uncertain.update(self.owned)
        self.streaming = self.tracking = False
        self.clear_force_feedback()
        self.set_tuning_axis(None)
        self.faulted = True
        self.report(str(error))

    def run(self):
        try:
            self.report(self.bus.open(self.listen_only))
            with self.cv:
                self.current = None
                if not self.listen_only and not self.pending:
                    self.pending = ("read", ())
                self.publish()
            self.loop()
        except CanProcessLost as error:
            self.connection_lost(error)
        except (ZlgError, OSError, AttributeError) as error:
            self.report(f"设备错误：{error}")
        finally:
            try:
                if self.bus.process is not None and self.owned and not self.done:
                    self.disable(self.owned.copy())
            except CanProcessLost as error:
                self.connection_lost(error)
            finally:
                if self.bus.process is not None:
                    try:
                        self.bus.close()
                    except CanProcessLost as error:
                        self.connection_lost(error)
                    except (ZlgError, OSError) as error:
                        self.report(str(error))
            self.set_tuning_axis(None)
            self.done = True
            self.current = None
            self.publish()

    def loop(self):
        while not self.done:
            with self.cv:
                command = self.pending
                self.pending = None
                self.current = command[0] if command else None
                self.bus.generation = self.bus.epoch.value
            try:
                if command:
                    self.dispatch(*command)
                elif self.tracking and monotonic() >= self.next_monitor:
                    self.sample_pose()
                elif self.streaming:
                    self.cycle()
                elif not self.faulted:
                    self.bus.request("receive", log=self.log)
            except OperationInterrupted:
                self.log("普通操作已中断，处理停止请求")
                # 部分使能或换模未核对时先逐轴失能；模式已知时由待处理的停止操作接管。
                if self.owned and (self.current == "enable" or not self.coherent):
                    self.disable(self.owned.copy())
                    with self.cv:
                        if self.pending and self.pending[0] == "stop":
                            # 已清队列并逐轴执行失能，保留回读结果供操作员确认。
                            self.pending = None
            except (ZlgError, OSError, ValueError, OverflowError) as error:
                self.tracking = False
                message = str(error)
                self.log(message)
                if self.owned:
                    self.disable(self.owned.copy() | self.uncertain)
                    self.report(f"{message}；{self.message}")
                else:
                    self.report(message)
                if not command and not self.streaming and not isinstance(error, JointOverspeed):
                    self.faulted = True
            with self.cv:
                self.current = None
                self.publish()
                if not self.streaming and not self.pending and not self.done:
                    self.cv.wait(0.005)
