"""独立调参工具的单节点周期调度和逐帧反馈记录，运行在 CAN 收发进程。"""

from contextlib import closing
from math import ceil, isfinite
from time import perf_counter

from dmarm.WinCycleTimer import WinCycleTimer
from dmarm.canfd.CanProcess import CanSession
from dmarm.canfd.DMMotor import Read
from dmarm.canfd.zlgcan import ZlgError
from .feedback_log import FeedbackLog

IDLE_RECORD_HZ = 50  # 只记录时向所选电机查询状态的频率，单位 Hz。


def command_frame(motor, mode, targets):
    """按回读量程校验输入，并使用项目已有的电机指令编码。"""
    if mode != motor.mode or mode not in (1, 2):
        raise ZlgError(f"ID {motor.node} 当前为 {motor.mode_text}，请读取并确认控制模式")
    position, velocity = targets[:2]
    if not all(isfinite(v) for v in targets):
        raise ZlgError("运动指令必须为有限数值")
    if abs(position) > motor.max_position:
        raise ZlgError(f"目标位置须在 ±{motor.max_position:g} rad 内")
    if mode == 2:
        if not 0 <= velocity <= motor.max_velocity:
            raise ZlgError(f"PV 速度上限须在 0～{motor.max_velocity:g} rad/s 内")
        data = motor.encode_pv(position, velocity)
    else:
        torque, kp, kd = targets[2:]
        if abs(velocity) > motor.max_velocity or abs(torque) > motor.output_limit:
            raise ZlgError(f"MIT 速度范围为 ±{motor.max_velocity:g} rad/s，力矩范围为 ±{motor.output_limit:g} N·m")
        if not (0 <= kp <= 500 and 0 <= kd <= 5):
            raise ZlgError("MIT 的 Kp 须在 0～500 之间，Kd 须在 0～5 之间")
        data = motor.encode_mit(position, velocity, torque, kp, kd)
        if data[:7] == b"\xff" * 7 and data[7] in (0xFB, 0xFC, 0xFD, 0xFE):
            raise ZlgError("该组 MIT 数值会编码为电机特殊指令，请调整目标")
    return motor.command_id, data


class MotorCommandSession(CanSession):
    def loop(self, timer):
        self.frame = None
        self.recorder = None
        self.log_name = self.notice = ""
        self.samples = 0
        self.node = None
        self.next_tick = 0.0
        with closing(WinCycleTimer()) as self.timer:
            try:
                super().loop(timer)
            finally:
                self.end_log()

    def start_log(self, node):
        self.recorder = FeedbackLog(node)
        self.log_name, self.node = self.recorder.name, node
        self.bus.on_feedback = self.recorder.append
        if self.frame is None:
            self.next_tick = perf_counter()

    def end_log(self):
        self.bus.on_feedback = None
        if self.recorder is not None:
            recorder, self.recorder = self.recorder, None
            try:
                recorder.close()
            finally:
                self.samples = recorder.samples

    def state(self):
        if self.recorder is not None and self.recorder.error is not None:
            try:
                self.end_log()
            except OSError as error:
                self.notice = str(error)
        notice, self.notice = self.notice, ""
        samples = self.recorder.samples if self.recorder is not None else self.samples
        return (self.frame is not None, self.recorder is not None, self.log_name, samples,
                self.hz, frozenset(self.owned), notice)

    def send_frame(self, node, frame):
        self.bus.exchange([frame], {node: Read.STATUS}, self.check_epoch)
        fb = self.bus.motors[node].feedback
        if fb.status != 1:
            raise ZlgError(f"ID {node} 指令反馈为 {fb.status_text}")

    def stop_after_error(self, error):
        self.frame = None
        logs = []
        self.disarm({self.node}, self.coherent, logs.append)
        return "；".join((str(error), *logs))

    def manage(self, op, args, logs):
        if op == "motion_state":
            self.heartbeat = perf_counter()
            return self.state()
        if op == "log_start":
            self.start_log(args[0])
            return self.state()
        if op == "log_stop":
            self.end_log()
            return self.state()
        if op in ("motion_once", "motion_start"):
            node, mode, targets, frequency = args
            if frequency not in (800, 900, 1000):
                raise ZlgError("持续发送频率须为 800、900 或 1000 Hz")
            self.bus.read(node, Read.MODE, self.check_epoch)
            frame = command_frame(self.bus.motors[node], mode, targets)
            if self.bus.read(node, Read.STATUS, self.check_epoch).status != 1:
                raise ZlgError(f"ID {node} 发送运动指令前须使能")
            self.owned.add(node)
            self.node = node
            start = perf_counter()
            try:
                self.send_frame(node, frame)
            except (OSError, ZlgError) as error:
                raise ZlgError(self.stop_after_error(error)) from error
            if op == "motion_start":
                self.frame, self.period = frame, 1 / frequency
                self.rate_start = self.heartbeat = perf_counter()
                self.next_tick = start + self.period
                self.rounds = self.hz = 0
            return self.state()
        if op in ("disable", "close"):
            self.frame = None
        if op == "close":
            self.end_log()
        return super().manage(op, args, logs)

    def next_request(self):
        """两个管理请求之间完成周期收发，界面刷新和文件显示均无需逐帧通信。"""
        while (self.frame is not None or self.recorder is not None) and not self.connection.poll():
            now = perf_counter()
            try:
                if self.frame is not None and now - self.heartbeat > self.max_age:
                    raise ZlgError("调参窗口通信超时")
                if now < self.next_tick:
                    self.timer.wait_until(min(self.next_tick, now + .002))
                    continue
                if self.frame is None:
                    self.bus.read(self.node, Read.STATUS, self.check_epoch)
                    period = 1 / IDLE_RECORD_HZ
                else:
                    self.send_frame(self.node, self.frame)
                    period = self.period
                    self.rounds += 1
                    elapsed = perf_counter() - self.rate_start
                    if elapsed >= 0.5:
                        self.hz = self.rounds / elapsed
                        self.rounds, self.rate_start = 0, perf_counter()
                # 以绝对时刻推进，错过的周期跳过，避免积压后集中补发。
                self.next_tick += period
                late = perf_counter() - self.next_tick
                if late > 0:
                    self.next_tick += ceil(late / period) * period
            except (OSError, ZlgError) as error:
                self.notice = self.stop_after_error(error) if self.frame is not None else str(error)
                try:
                    self.end_log()
                except OSError as close_error:
                    self.notice += f"；关闭日志失败：{close_error}"
        return super().next_request()
