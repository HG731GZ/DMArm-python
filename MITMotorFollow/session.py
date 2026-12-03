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
from .run_log import FollowLog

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
    use_leader_velocity: int  # 1 取主轴实测速度，0 取零速度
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
    log_directory: str
    log_error: str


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
        self.recorder = None
        self.log_directory = self.log_error = ""
        with closing(WinCycleTimer()) as self.timer:
            try:
                super().loop(timer)
            except BaseException as error:
                if self.recorder is not None:
                    self.stop_pair(self.owned.copy(), f"CAN 会话退出（{type(error).__name__}）{error}", "会话中断")
                raise
            finally:
                if self.recorder is not None:
                    self.close_log()

    def view(self):
        block = self.samples.tobytes()
        del self.samples[:]
        feedback = (self.bus.motors[n].feedback for n in NODES)
        states = tuple(fb.status if fb is not None else None for fb in feedback)
        return FollowView(self.run_id, self.running, tuple(sorted(self.owned)), self.limits, states,
                          self.hz, self.missed, self.max_interval_ms, self.settings, self.message, block,
                          self.log_directory, self.recorder.error if self.recorder is not None else self.log_error)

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

    def log_stop_context(self, event, reason):
        now = perf_counter()
        self.recorder.event(event, f"{reason} | 阶段={self.phase} 已完成拍={self.cycles} "
                            f"累计漏拍={self.missed} CAN累计 TX={self.bus.tx} RX={self.bus.rx} 失败={self.bus.failed}")
        if self.tick_at is not None:
            self.recorder.event("控制时序", f"最近尝试第 {self.attempt_cycle} 拍，与前一有效拍间隔 {self.attempt_interval_ms:.3f} ms，"
                                f"距该拍起始 {(now - self.tick_at) * 1000:.3f} ms，界面心跳龄 {(now - self.heartbeat) * 1000:.3f} ms")
        if self.target is not None:
            pos, vel, pd, settings = self.target
            self.recorder.event("该拍目标", f"0x02 p={pos:+.7f} rad v={vel:+.6f} rad/s 预计 PD={pd:+.5f} N·m "
                                f"上限=±{self.follower.max_torque * TORQUE_LIMIT_RATIO:.5f} N·m "
                                f"Kp={settings.kp:g} Kd={settings.kd:g}")
        # 失能命令及随后的状态回读会覆盖反馈，此处先保存两台电机各自的最后现场。
        for n in NODES:
            motor = self.bus.motors[n]
            fb = motor.feedback
            detail = "未取得反馈" if fb is None else (
                f"{fb.status_text} p={fb.position:+.7f} rad v={fb.velocity:+.6f} rad/s τ={fb.torque:+.5f} N·m "
                f"MOS={fb.mos} °C 转子={fb.rotor} °C 反馈龄={(now - motor.feedback_at) * 1000:.3f} ms "
                f"板卡时刻={fb.rx_timestamp_us} µs")
            self.recorder.event("失能前反馈", f"0x{n:02X} {detail}")

    def close_log(self):
        self.log_error = self.recorder.close()
        self.recorder = None

    def stop_pair(self, nodes, message, event):
        if self.recorder is not None:
            self.log_stop_context(event, message)
        if self.running and self.cycles > 1:
            self.hz = (self.cycles - 1) / (self.previous_tick - self.started_at)
        self.running = False
        details = []

        def record_readback(detail):
            details.append(detail)
            if self.recorder is not None:
                self.recorder.event("失能回读", detail)

        if nodes:
            self.stopped_generation = self.epoch.value
            self.owned.update(nodes)
            result = self.disarm(set(nodes), self.coherent, record_readback)
            if result.uncertain:
                message += "。失能未确认：" + "、".join(f"0x{n:02X}" for n in sorted(result.uncertain))
                message += "。" + "；".join(details)
            else:
                message += "。已回读确认失能"
            if result.queue_error:
                message += f"。清发送队列失败：{result.queue_error}"
        self.message = message
        if self.recorder is not None:
            self.recorder.event("记录结束", f"{message} | 完整采样={self.cycles} 平均频率={self.hz:.1f} Hz "
                                f"最大拍间隔={self.max_interval_ms:.3f} ms")
            self.close_log()

    def check_enabled(self):
        for n in NODES:
            fb = self.bus.motors[n].feedback
            if fb.status != 1:
                raise ZlgError(f"0x{n:02X} 反馈为{fb.status_text}")

    def start_follow(self, settings, relative):
        if self.running or self.owned:
            raise ZlgError("请先停止跟随并确认两轴失能")
        self.log_directory = self.log_error = ""
        try:
            self.recorder = FollowLog(Sample._fields)
        except OSError as error:
            self.log_error = f"无法创建本次自动日志：{error}"
            raise ZlgError(self.log_error) from error
        self.log_directory = str(self.recorder.directory)
        self.settings = settings
        self.run_id += 1
        self.cycles = self.rounds = self.missed = 0
        self.hz = self.max_interval_ms = 0.
        self.previous_tick = self.tick_at = self.target = None
        self.phase = "核对参数与回读设备"
        self.recorder.event("启动请求", f"{'相对角' if relative else '绝对角'} Kp={settings.kp:g} Kd={settings.kd:g} "
                            f"速度参考={'0x01 实测' if settings.use_leader_velocity else '零速度'}，两轴前馈=0 N·m。"
                            f"目标 {CONTROL_HZ} Hz，反馈限龄 {FEEDBACK_MAX_AGE_S * 1000:g} ms，"
                            f"心跳限龄 {self.max_age * 1000:g} ms，PD 上限 {TORQUE_LIMIT_RATIO:.0%} Tmax")
        settings.validate()
        self.inspect_pair()
        for n, (p, v, t) in zip(NODES, self.limits):
            fb = self.bus.motors[n].feedback
            self.recorder.event("设备回读", f"0x{n:02X} 反馈 ID=0x{self.bus.feedback_ids[n]:X} "
                                f"模式={self.bus.motors[n].mode_text} 状态={fb.status_text} "
                                f"Pmax={p:g} rad Vmax={v:g} rad/s Tmax={t:g} N·m")
            if fb.status != 0:
                raise ZlgError(f"0x{n:02X} 当前为{fb.status_text}，请先使两轴失能")
        switching = tuple(n for n in NODES if self.bus.motors[n].mode != 1)
        if switching:
            self.phase = "切换 MIT 模式"
            self.coherent = False
            self.bus.write_modes(1, switching, {}, self.check_epoch, None)
            self.coherent = True
        self.phase = "开启发送队列与使能两轴"
        self.bus.backend.enable_transmit_queue()
        # 使能帧即将下发，即使其中一台回包丢失也对两台执行失能确认。
        self.owned.update(NODES)
        self.bus.exchange([(n, b"\xff" * 7 + b"\xfc") for n in NODES], STATUS_REPLIES, self.check_epoch)
        self.bus.exchange([self.bus.motors[n].empty_target() for n in NODES], STATUS_REPLIES, self.check_epoch)
        self.check_enabled()
        self.leader, self.follower = (self.bus.motors[n] for n in NODES)
        self.leader_frame = self.leader.empty_target()
        self.offset = self.follower.feedback.position - self.leader.feedback.position if relative else 0.
        self.recorder.event("跟随开始", f"两轴已使能，0x01 起点={self.leader.feedback.position:+.7f} rad "
                            f"0x02 起点={self.follower.feedback.position:+.7f} rad 位置偏移={self.offset:+.7f} rad")
        self.next_tick = self.rate_start = self.started_at = self.heartbeat = perf_counter()
        self.running = True
        self.tick(self.started_at)
        self.next_tick += PERIOD_S
        self.message = "正在跟随，两轴力矩前馈均为 0 N·m"

    def check_live(self):
        self.check_epoch()
        now = perf_counter()
        if now >= self.feedback_deadline:
            age_ms = (now - self.feedback_deadline + FEEDBACK_MAX_AGE_S) * 1000
            raise ZlgError(f"本拍所用反馈龄 {age_ms:.3f} ms 超过 {FEEDBACK_MAX_AGE_S * 1000:g} ms 上限")
        if now - self.heartbeat >= self.max_age:
            raise ZlgError(f"调参窗口通信超时，心跳龄 {(now - self.heartbeat) * 1000:.3f} ms（上限 {self.max_age * 1000:g} ms）")

    def tick(self, now):
        self.phase = "生成目标与检查发送条件"
        self.tick_at, self.attempt_cycle, self.target = now, self.cycles + 1, None
        self.attempt_interval_ms = (now - self.previous_tick) * 1000 if self.previous_tick is not None else nan
        lead, previous = self.leader.feedback, self.follower.feedback
        self.feedback_deadline = min(self.leader.feedback_at, self.follower.feedback_at) + FEEDBACK_MAX_AGE_S
        self.check_live()
        kp, kd, use_velocity = self.settings
        position = lead.position + self.offset
        velocity = lead.velocity if use_velocity else 0.
        pd = kp * (position - previous.position) + kd * (velocity - previous.velocity)
        self.target = position, velocity, pd, self.settings
        frame = command_frame(self.follower, 1, (position, velocity, 0., kp, kd))
        limit = self.follower.max_torque * TORQUE_LIMIT_RATIO
        if abs(pd) > limit:
            raise ZlgError(f"0x02 预计 PD 力矩 {pd:+.3f} N·m 超过 ±{limit:.3f} N·m")
        # 同拍批发，中间不经过界面。0x02 使用上一批已确认的 0x01 反馈，本批回包供下一拍使用。
        self.phase = "提交指令并等待双轴回包"
        exchange_at = perf_counter()
        self.bus.exchange((self.leader_frame, frame), STATUS_REPLIES, self.check_live, queued=True)
        exchange_ms = (perf_counter() - exchange_at) * 1000
        self.phase = "校验本拍回包"
        self.check_live()
        self.check_enabled()
        actual = self.follower.feedback
        if self.previous_tick is not None:
            self.max_interval_ms = max(self.max_interval_ms, self.attempt_interval_ms)
            self.rounds += 1
        sample = Sample(now - self.started_at, self.attempt_interval_ms, lead.position, lead.velocity,
                        position, velocity, actual.position, actual.velocity, position - actual.position,
                        pd, actual.torque, kp, kd, int(use_velocity), lead.rx_timestamp_us, actual.rx_timestamp_us)
        self.samples.extend(sample)
        self.recorder.sample(sample, self.attempt_cycle, self.missed, exchange_ms, lead, actual)
        self.previous_tick = now
        self.cycles += 1
        if now - self.rate_start >= .5:
            self.hz = self.rounds / (now - self.rate_start)
            self.rate_start, self.rounds = now, 0
        if abs(self.leader.feedback.position - lead.position) > self.leader.max_position:
            raise ZlgError("0x01 的位置反馈跨过编码量程边界，请重新对齐起点")
        self.phase = "等待下一拍"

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
                self.stop_pair(self.owned.copy(), "界面请求停止或关闭连接", "操作中止")
            except (OSError, ZlgError) as error:
                self.stop_pair(self.owned.copy(), str(error), "故障触发")
        return super().next_request()

    def manage(self, op, args, logs):
        if op == "pair_read":
            self.inspect_pair()
            self.message = "两台电机的模式、量程和状态已回读"
        elif op == "pair_start":
            try:
                self.start_follow(*args)
            except OperationInterrupted:
                self.stop_pair(self.owned.copy(), "界面请求中止启动", "操作中止")
            except (OSError, ZlgError) as error:
                self.stop_pair(self.owned.copy(), str(error), "故障触发")
        elif op == "pair_apply":
            self.check_epoch()
            if self.running:
                settings, = args
                settings.validate()
                self.settings = settings
                self.recorder.event("参数变更", f"自第 {self.cycles + 1} 拍起 Kp={settings.kp:g} Kd={settings.kd:g} "
                                    f"速度参考={'0x01 实测' if settings.use_leader_velocity else '零速度'}")
                self.heartbeat = perf_counter()
                self.message = f"当前跟随参数已更新　Kp {settings.kp:g}　Kd {settings.kd:g}"
        elif op == "pair_state":
            self.heartbeat = perf_counter()
        elif op in ("pair_stop", "pair_release"):
            nodes = NODES if op == "pair_stop" else self.owned.copy()
            # 界面先中断当前控制拍。若该拍已执行本次失能，直接返回同一次回读结果。
            if nodes and self.stopped_generation != self.request_epoch:
                reason = "操作者请求停止跟随" if op == "pair_stop" else "操作者请求关闭连接"
                self.stop_pair(nodes, reason, "操作停止")
        else:
            if op == "close" and self.recorder is not None:
                self.stop_pair(self.owned.copy(), "CAN 通道关闭", "关闭连接")
            return super().manage(op, args, logs)
        return self.view()
