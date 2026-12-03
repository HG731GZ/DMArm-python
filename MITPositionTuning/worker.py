"""六轴 MIT 调参控制线程，复用项目的 CAN FD 周期确认、指令时限和失能回读。"""

from dataclasses import dataclass, replace
from enum import Enum, auto
from math import degrees, isfinite
from time import perf_counter

import numpy as np

from dmarm.canfd.CanWorker import JOINTS, CanWorker
from dmarm.control.Robot_UR import Robot_UR
from .experiment import Gains, Trial


class Phase(Enum):
    DRAG = auto()
    APPROACH = auto()
    READY = auto()
    PLAY = auto()
    STEP = auto()


@dataclass(frozen=True)
class ApproachSettings:
    speed: float
    tolerance: float
    still_speed: float
    dwell: float
    settle_timeout: float

    def __post_init__(self):
        values = (self.speed, self.tolerance, self.still_speed, self.dwell, self.settle_timeout)
        if not all(isfinite(v) and v > 0 for v in values) or self.dwell > self.settle_timeout:
            raise ValueError("接近速度和停稳参数须为正数，连续停稳时间不能超过到位等待时限")


ZERO = np.zeros(6)
DRAG_GAINS = Gains((0.,) * 6, (0.,) * 6)


class TuningWorker(CanWorker):
    managed_nodes = JOINTS
    managed_name = "六轴"

    def __init__(self, bus, model, gravity_gain, approach, queued_cycles):
        self.model = model
        self.gravity_data = model.model.createData()
        self.gravity_gain = np.asarray(gravity_gain)
        self.approach = approach
        self.joints = tuple(bus.motors[n] for n in JOINTS)
        self.last_trial = None
        self.clear_motion()
        super().__init__(bus, False, approach.speed, 0.1, queued_cycles=queued_cycles, friction=None,
                         force_feedback_max_age=bus.command_max_age, limits_warning=None)

    def clear_motion(self):
        self.phase = Phase.DRAG
        self.gains = DRAG_GAINS
        self.trajectory = self.trial = None

    def publish(self):
        # 界面只读取控制线程完成本轮收发后的阶段，和通道状态一起发布。
        with self.cv:
            super().publish()
            if self.streaming:
                self.state = replace(self.state, gravity=True)
            self.published_motion = self.phase, self.last_trial

    def tuning_snapshot(self):
        with self.cv:
            state, messages = self.snapshot()
            phase, result = self.published_motion
            return state, messages, phase, result

    @staticmethod
    def can_enable(state):
        return (state.opened and not state.streaming and state.coherent and not state.faulted
                and not state.uncertain and (state.verified.issuperset(JOINTS) or state.owned.issuperset(JOINTS)))

    def can_close(self):
        with self.cv:
            return not (self.owned or self.uncertain or self.streaming or self.current or self.pending)

    def disable(self, nodes):
        self.clear_motion()
        return super().disable(nodes)

    def dispatch(self, action, args):
        if action == "enable":
            if self.can_enable(self.state):
                self.start_mit()
            else:
                self.report("先完成六轴模式及使能状态回读")
        elif action == "stop":
            if self.streaming:
                self.resume_drag("动作已停止，重力补偿已接管，可自由拖动")
        elif action in ("prepare", "play", "step"):
            if not self.state.can_tune:
                self.report("请先开启六轴重力补偿")
                return
            self.refresh_cycle_feedback()
            if action == "play":
                if self.phase is Phase.READY:
                    self.start_playback()
                else:
                    self.report("播放前须先移至起点并确认六轴停稳")
            elif self.phase is not Phase.DRAG:
                self.report("请先结束当前动作")
            elif action == "prepare":
                try:
                    self.prepare(*args)
                except ValueError as error:
                    self.report(str(error))
            else:
                self.start_step(*args)
        else:
            super().dispatch(action, args)

    def start_mit(self):
        switching = tuple(m.node for m in self.joints if m.mode != 1)
        if self.owned:
            self.change_running_mode(switching, 1)
        else:
            if switching:
                self.switch_mode(1, switching)
            self.enable(JOINTS)
        self.torque_limits = np.array([m.output_limit for m in self.joints])
        self.start_cycles()
        self.resume_drag("六轴 MIT 重力补偿已开启，可自由拖动")

    def measured_q(self):
        # 保留实际电机圈数，目标、误差和曲线在同一个连续 DH 坐标系下比较。
        return np.array([m.feedback.position for m in self.joints]) / Robot_UR.ratio

    def send_reference(self, target, velocity) -> str | None:
        stamp = self.refresh_cycle_feedback()
        motor_q = np.array([m.feedback.position for m in self.joints])
        gravity = self.model.motor_gravity(Robot_UR.motor2dh(motor_q), self.gravity_data) * self.gravity_gain
        ff = np.clip(gravity, -self.torque_limits, self.torque_limits)
        p, v = target * Robot_UR.ratio, velocity * Robot_UR.ratio
        if self.phase is not Phase.DRAG:
            motor_v = np.array([m.feedback.velocity for m in self.joints])
            # 驱动的力矩字段只限制前馈。依据本拍反馈另行核对机内 PD 与前馈合力矩的估计值。
            total = self.gains.kp * (p - motor_q) + self.gains.kd * (v - motor_v) + ff
            for motor, torque in zip(self.joints, total):
                if motor.mode == 1 and abs(torque) > motor.output_limit:
                    return f"J{motor.node} 预计合力矩 {torque:+.2f} N·m 超过 ±{motor.output_limit:.2f} N·m"
        for motor, pos, vel, torque, kp, kd in zip(self.joints, p, v, ff, self.gains.kp, self.gains.kd):
            # PV 轴在换模时已经锁存持位帧，每一轮沿用该帧。
            if motor.mode == 1:
                self.targets[motor.node] = motor.command_id, motor.encode_mit(pos, vel, torque, kp, kd)
        # 等到本批目标的六轴回包收齐，曲线中的实测值与目标来自同一批次。
        self.transmit_cycle(stamp, stamp + self.bus.command_max_age, wait_applied=True)
        return None

    def resume_drag(self, message):
        self.clear_motion()
        holding = tuple(m.node for m in self.joints if m.mode == 2)
        if holding:
            # 交接前一拍先撤去被测轴阶跃，回读换模后再确认六轴重力前馈首帧。
            self.change_running_mode(holding, 1)
        else:
            self.send_reference(ZERO, ZERO)
        self.report(message)

    def prepare(self, trajectory, rate, gains):
        origin = self.measured_q()
        shift = trajectory.prepare(origin, rate, self.bus.motors)
        self.goal = trajectory.position[0] + shift
        self.travel = self.goal - origin
        # 三次插值的峰值速度是平均速度的 1.5 倍，六轴同步到达且两端速度为零。
        speed = np.minimum(self.approach.speed, [m.max_velocity / abs(r) for m, r in zip(self.joints, Robot_UR.ratio)])
        self.move_time = 1.5 * np.max(np.abs(self.travel) / speed)
        self.origin, self.shift, self.rate = origin, shift, rate
        self.move_started = perf_counter()
        self.settled_since = None
        self.trajectory, self.gains, self.phase = trajectory, gains, Phase.APPROACH
        self.report(f"正在移至轨迹起点，规划用时 {self.move_time:.1f} s")

    def at_start(self):
        velocity = Robot_UR.joint_velocity(self.joint_sample.feedback)
        return (np.max(np.abs(self.measured_q() - self.goal)) <= self.approach.tolerance
                and np.max(np.abs(velocity)) <= self.approach.still_speed)

    def start_playback(self):
        if not self.at_start():
            self.resume_drag("实测姿态已离开停稳范围，请重新移至起点")
            return
        self.trial = Trial(f"{self.trajectory.name} · {self.rate:g} ×", self.gains, self.joint_sample.sampled_at,
                           self.trajectory.time[-1] / self.rate)
        self.record(self.goal)
        self.phase = Phase.PLAY
        self.report(f"正在回放 {self.trial.title}")

    def start_step(self, axis, delta, duration, gains):
        if axis not in JOINTS or not isfinite(delta) or delta == 0 or not isfinite(duration) or duration <= 0:
            self.report("阶跃需要有效轴、非零增量和正的保持时间")
            return
        motor = self.bus.motors[axis]
        motor_delta = delta * Robot_UR.ratio[axis - 1]
        range_message = f"J{axis} 阶跃终点超出电机位置量程 ±{motor.max_position:g} rad"
        if abs(motor.feedback.position + motor_delta) > motor.max_position:
            self.report(range_message)
            return
        self.hold_other_axes(axis, latch_pv=True)
        # 首批 PV 持位已经确认。被测轴按这一拍的实测角起跳，其余轴取已下发的原位目标。
        if abs(motor.feedback.position + motor_delta) > motor.max_position:
            self.resume_drag(f"{range_message}，已恢复拖动")
            return
        origin = np.array([m.feedback.position if m.node == axis else self.commands[m.node]
                           for m in self.joints]) / Robot_UR.ratio
        goal = origin.copy()
        goal[axis - 1] += delta
        self.goal, self.gains = goal, gains
        self.trial = Trial(f"J{axis} 阶跃 {degrees(delta):+g}° · {duration:g} s", gains,
                           self.joint_sample.sampled_at, duration, axis, delta)
        self.record(origin)
        self.phase = Phase.STEP
        self.report(f"{self.trial.title}，其余五轴已确认 PV 持位")

    def record(self, target):
        feedforward = (self.commands[m.node] if m.mode == 1 else np.nan for m in self.joints)
        self.trial.record(self.joint_sample.sampled_at, target, self.measured_q(), feedforward)

    def check_arrival(self, elapsed):
        stamp = self.joint_sample.sampled_at
        if self.at_start():
            if self.settled_since is None:
                self.settled_since = stamp
            if stamp - self.settled_since >= self.approach.dwell:
                self.phase = Phase.READY
                self.report("六轴已在起点停稳，保持当前位置，等待确认开始播放")
                return
        else:
            self.settled_since = None
        if elapsed >= self.move_time + self.approach.settle_timeout:
            error = self.goal - self.measured_q()
            i = np.argmax(np.abs(error))
            self.resume_drag(f"起点停稳超时，最大位置误差 J{i + 1} {degrees(error[i]):+.2f}°，已恢复拖动")

    def cycle(self, *, include_friction=False):
        now = perf_counter()
        if self.phase is Phase.DRAG:
            self.send_reference(ZERO, ZERO)
            return
        target, velocity = self.goal, ZERO
        if self.phase is Phase.APPROACH:
            elapsed = now - self.move_started
            if elapsed < self.move_time:
                u = elapsed / self.move_time
                target = self.origin + self.travel * (u * u * (3 - 2 * u))
                velocity = self.travel * (6 * u * (1 - u) / self.move_time)
        elif self.phase in (Phase.PLAY, Phase.STEP):
            elapsed = now - self.trial.started_at
            if self.phase is Phase.PLAY:
                target, velocity = self.trajectory.target(elapsed, self.rate, self.shift)
        limit_message = self.send_reference(target, velocity)
        if limit_message:
            self.resume_drag(f"{limit_message}，已撤去位置控制，恢复拖动")
            return
        if self.phase is Phase.APPROACH and elapsed >= self.move_time:
            self.check_arrival(elapsed)
        elif self.phase is Phase.READY and not self.at_start():
            self.resume_drag("六轴已离开起点停稳范围，请重新移至起点")
        elif self.phase in (Phase.PLAY, Phase.STEP):
            self.record(target)
            if elapsed >= self.trial.duration:
                completed = self.trial
                self.resume_drag("采集完成，已恢复重力补偿拖动")
                self.last_trial = completed
