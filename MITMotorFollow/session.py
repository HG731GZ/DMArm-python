"""双电机 MIT 跟随。定时、读反馈、算目标和发送均在独占 CAN FD 的进程内完成。"""

from array import array
from contextlib import closing
from dataclasses import dataclass
from math import isfinite, nan
from time import perf_counter
from typing import NamedTuple

from dmarm.WinCycleTimer import WinCycleTimer
from dmarm.canfd.CanProcess import CanSession
from dmarm.canfd.DMMotor import MODE_NAMES, Read
from dmarm.canfd.USBCANFD import OperationInterrupted
from dmarm.canfd.zlgcan import ZlgError
from MotorParamSet.motion import command_frame

LEADER, FOLLOWER = 0x01, 0x02
NODES = (LEADER, FOLLOWER)
STATUS_REPLIES = dict.fromkeys(NODES, Read.STATUS)
CONTROL_HZ = 1000  # 每秒完成的双轴控制批次目标数，单位 Hz
PERIOD_S = 1 / CONTROL_HZ
FEEDBACK_MAX_AGE_S = 0.020  # 用于跟随的两轴反馈有效期，单位 s
TORQUE_LIMIT_RATIO = 0.95  # 按 0x02 实机 Tmax 计算 PD 合力矩估计值的上限


class Settings(NamedTuple):
    kp: float
    kd: float
    use_leader_velocity: bool

    def validate(self):
        if not (isfinite(self.kp) and 0 <= self.kp <= 500 and isfinite(self.kd) and 0 <= self.kd <= 5):
            raise ZlgError("MIT 的 Kp 须在 0～500，Kd 须在 0～5")


class Sample(NamedTuple):
    elapsed_s: float
    interval_ms: float
    leader_position_rad: float
    leader_velocity_rad_s: float
    target_position_rad: float
    target_velocity_rad_s: float
    follower_position_rad: float
    follower_velocity_rad_s: float
    error_rad: float
    estimated_pd_nm: float
    follower_torque_nm: float
    kp: float
    kd: float
    use_leader_velocity: bool
    leader_rx_us: int
    follower_rx_us: int


@dataclass(frozen=True)
class FollowView:
    run_id: int
    running: bool
    owned: tuple
    limits: tuple
    statuses: tuple
    hz: float
    missed: int
    max_interval_ms: float
    settings: Settings | None
    message: str
    samples: bytes


class FollowSession(CanSession):
    def loop(self, timer):
        self.running = False
        self.run_id = self.missed = 0
        self.max_interval_ms = 0.
        self.settings = None
        self.limits = ()
        self.samples = array("d")
        self.message = ""
        self.stopped_generation = None
        with closing(WinCycleTimer()) as self.timer:
            super().loop(timer)

    def view(self):
        block = self.samples.tobytes()
        del self.samples[:]
        feedback = (self.bus.motors[n].feedback for n in NODES)
        states = tuple(fb.status if fb is not None else None for fb in feedback)
        return FollowView(self.run_id, self.running, tuple(sorted(self.owned)), self.limits, states,
                          self.hz, self.missed, self.max_interval_ms, self.settings, self.message, block)

    def inspect_pair(self):
        limits = []
        for n in NODES:
            mode = self.bus.read(n, Read.MODE, self.check_epoch)
            if mode not in MODE_NAMES:
                raise ZlgError(f"0x{n:02X} 模式寄存器值 {mode} 未识别")
            limits.append(self.bus.read_limits(n, self.check_epoch))
            self.bus.read(n, Read.STATUS, self.check_epoch)
        self.limits = tuple(limits)
        self.coherent = True

    def stop_pair(self, nodes, message):
        if self.running and self.cycles > 1:
            self.hz = (self.cycles - 1) / (self.previous_tick - self.started_at)
        self.running = False
        if nodes:
            details = []
            self.stopped_generation = self.epoch.value
            self.owned.update(nodes)
            result = self.disarm(set(nodes), self.coherent, details.append)
            if result.uncertain:
                message += "。失能未确认：" + "、".join(f"0x{n:02X}" for n in sorted(result.uncertain))
                message += "。" + "；".join(details)
            else:
                message += "。已回读确认失能"
            if result.queue_error:
                message += f"。清发送队列失败：{result.queue_error}"
        self.message = message

    def check_enabled(self):
        for n in NODES:
            fb = self.bus.motors[n].feedback
            if fb.status != 1:
                raise ZlgError(f"0x{n:02X} 反馈为{fb.status_text}")

    def start_follow(self, settings, relative):
        settings.validate()
        if self.running or self.owned:
            raise ZlgError("请先停止跟随并确认两轴失能")
        self.inspect_pair()
        for n in NODES:
            fb = self.bus.motors[n].feedback
            if fb.status != 0:
                raise ZlgError(f"0x{n:02X} 当前为{fb.status_text}，请先使两轴失能")
        switching = tuple(n for n in NODES if self.bus.motors[n].mode != 1)
        if switching:
            self.coherent = False
            self.bus.write_modes(1, switching, {}, self.check_epoch, None)
            self.coherent = True
        self.bus.backend.enable_transmit_queue()
        # 使能帧即将下发，即使其中一台回包丢失也对两台执行失能确认。
        self.owned.update(NODES)
        self.bus.exchange([(n, b"\xff" * 7 + b"\xfc") for n in NODES], STATUS_REPLIES, self.check_epoch)
        self.bus.exchange([self.bus.motors[n].empty_target() for n in NODES], STATUS_REPLIES, self.check_epoch)
        self.check_enabled()
        self.leader, self.follower = (self.bus.motors[n] for n in NODES)
        self.leader_frame = self.leader.empty_target()
        self.offset = self.follower.feedback.position - self.leader.feedback.position if relative else 0.
        self.settings = settings
        self.run_id += 1
        self.cycles = self.rounds = self.missed = 0
        self.hz = self.max_interval_ms = 0.
        self.previous_tick = None
        self.next_tick = self.rate_start = self.started_at = self.heartbeat = perf_counter()
        self.running = True
        self.tick(self.started_at)
        self.next_tick += PERIOD_S
        self.message = "正在跟随，两轴力矩前馈均为 0 N·m"

    def check_live(self):
        self.check_epoch()
        now = perf_counter()
        if now >= self.feedback_deadline:
            raise ZlgError(f"双轴反馈已超过 {FEEDBACK_MAX_AGE_S * 1000:g} ms 有效期")
        if now - self.heartbeat >= self.max_age:
            raise ZlgError("调参窗口通信超时")

    def tick(self, now):
        lead, previous = self.leader.feedback, self.follower.feedback
        self.feedback_deadline = min(self.leader.feedback_at, self.follower.feedback_at) + FEEDBACK_MAX_AGE_S
        self.check_live()
        kp, kd, use_velocity = self.settings
        position = lead.position + self.offset
        velocity = lead.velocity if use_velocity else 0.
        frame = command_frame(self.follower, 1, (position, velocity, 0., kp, kd))
        pd = kp * (position - previous.position) + kd * (velocity - previous.velocity)
        limit = self.follower.max_torque * TORQUE_LIMIT_RATIO
        if abs(pd) > limit:
            raise ZlgError(f"0x02 预计 PD 力矩 {pd:+.3f} N·m 超过 ±{limit:.3f} N·m")
        # 同拍批发，中间不经过界面。0x02 使用上一批已确认的 0x01 反馈，本批回包供下一拍使用。
        self.bus.exchange((self.leader_frame, frame), STATUS_REPLIES, self.check_live, queued=True)
        self.check_live()
        self.check_enabled()
        actual = self.follower.feedback
        interval = nan
        if self.previous_tick is not None:
            interval = (now - self.previous_tick) * 1000
            self.max_interval_ms = max(self.max_interval_ms, interval)
            self.rounds += 1
        self.samples.extend(Sample(now - self.started_at, interval, lead.position, lead.velocity,
                                   position, velocity, actual.position, actual.velocity, position - actual.position,
                                   pd, actual.torque, kp, kd, use_velocity, lead.rx_timestamp_us, actual.rx_timestamp_us))
        self.previous_tick = now
        self.cycles += 1
        if now - self.rate_start >= .5:
            self.hz = self.rounds / (now - self.rate_start)
            self.rate_start, self.rounds = now, 0
        if abs(self.leader.feedback.position - lead.position) > self.leader.max_position:
            raise ZlgError("0x01 的位置反馈跨过编码量程边界，请重新对齐起点")

    def next_request(self):
        while self.running and not self.connection.poll():
            try:
                self.timer.wait_until(self.next_tick)
                now = perf_counter()
                # 从原定时刻推进，漏过的整拍计数。同一时隙最多发送一批。
                skipped = int(max(0., now - self.next_tick) / PERIOD_S)
                self.missed += skipped
                self.next_tick += (skipped + 1) * PERIOD_S
                self.tick(now)
            except OperationInterrupted:
                self.stop_pair(self.owned.copy(), "跟随已中止")
            except (OSError, ZlgError) as error:
                self.stop_pair(self.owned.copy(), str(error))
        return super().next_request()

    def manage(self, op, args, logs):
        if op == "pair_read":
            self.inspect_pair()
            self.message = "两台电机的模式、量程和状态已回读"
        elif op == "pair_start":
            try:
                self.start_follow(*args)
            except OperationInterrupted:
                self.stop_pair(self.owned.copy(), "启动已中止")
            except (OSError, ZlgError) as error:
                self.stop_pair(self.owned.copy(), str(error))
        elif op == "pair_apply":
            self.check_epoch()
            if self.running:
                settings, = args
                settings.validate()
                self.settings = settings
                self.heartbeat = perf_counter()
                self.message = f"当前跟随参数已更新　Kp {settings.kp:g}　Kd {settings.kd:g}"
        elif op == "pair_state":
            self.heartbeat = perf_counter()
        elif op in ("pair_stop", "pair_release"):
            nodes = NODES if op == "pair_stop" else self.owned.copy()
            # 界面先中断当前控制拍。若该拍已执行本次失能，直接返回同一次回读结果。
            if nodes and self.stopped_generation != self.request_epoch:
                self.stop_pair(nodes, "跟随已停止")
        else:
            return super().manage(op, args, logs)
        return self.view()
