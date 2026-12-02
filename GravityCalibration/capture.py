"""六轴 PV 定位、被测轴 MIT 双向扫力矩和采集终止时的持位交接。"""

from time import perf_counter
from math import degrees, sqrt

import numpy as np

from dmarm.control.ArmController import ArmController
from dmarm.control.Robot_UR import Robot_UR
from .poses import ROLE_NAMES
from .sweep import ScanStopped, SweepDrive


class Capture:
    def __init__(self, worker, plan, settings, cancelled):
        self.worker, self.plan, self.settings = worker, plan, settings
        self.cancelled = cancelled
        self.next_display = 0.

    def update(self):
        self.worker.checkpoint()
        if self.cancelled.is_set():
            raise ScanStopped("操作者中止重力标定")
        if perf_counter() >= self.next_display:
            self.worker.publish()
            self.next_display = perf_counter() + 0.1

    def approach_pv(self, target):
        """按规划时间同步发送六轴五次轨迹的位置给定。"""
        w, cfg = self.worker, self.settings
        w.phase = "PV 同步接近"
        self.update()
        w.cycle()
        ratio = np.array(Robot_UR.ratio)
        # 从当前已确认的 PV 给定值衔接，换模或使能后的首个给定值已锁存实测角。
        start = np.array([w.commands[n] for n in range(1, 7)]) / ratio
        # 终点与 PV 帧使用相同的浮点精度，已处于该给定值的轴保持原参考。
        targets = ArmController.motor_targets(target)
        endpoint = np.array([targets[n] for n in range(1, 7)], dtype=np.float32) / ratio
        delta = endpoint - start
        length = np.max(abs(delta))
        # h(u)=10u³−15u⁴+6u⁵，一阶导数峰值 15/8，二阶导数绝对峰值 10/√3。
        duration = max(1.875 * length / cfg.approach_speed,
                       sqrt((10 / sqrt(3)) * length / cfg.approach_accel))
        elapsed = 0.
        last = perf_counter()
        deadline = last + cfg.approach_factor * duration + cfg.approach_extra
        if duration > 0:
            w.report(f"PV 五次规划，最大行程 {degrees(length):.2f}°，计划 {duration:.2f} s")
        while elapsed < duration:
            now = perf_counter()
            if now >= deadline:
                raise ScanStopped(f"PV 接近超时，轨迹发送进度 {elapsed:.2f}/{duration:.2f} s")
            elapsed = min(duration, elapsed + min(now - last, cfg.step_time))
            last = now
            u = elapsed / duration
            reference = start + delta * (u**3 * (10 + u * (-15 + 6 * u)))
            w.set_positions(ArmController.motor_targets(reference))
            self.update()
            w.cycle()

    def position_pv(self, target, starting_axis=None):
        """使用连续角检查六轴实测位置和速度，持续到位后才允许下一段。"""
        w, cfg = self.worker, self.settings
        self.approach_pv(target)
        w.phase = "PV 到位停稳"
        positions = ArmController.motor_targets(target)
        goals = np.array([positions[n] for n in range(1, 7)])
        tolerances = np.full(6, cfg.position_tolerance)
        if starting_axis is not None:
            tolerances[starting_axis - 1] = min(cfg.position_tolerance, self.plan.max_deviation)
        distance = max(abs(pos - w.bus.motors[n].feedback.position) for n, pos in positions.items())
        deadline = perf_counter() + cfg.settle_factor * distance / cfg.pv_speed + cfg.settle_extra + cfg.settle_time
        self.update()
        w.set_positions(positions)
        stable_since = None
        window_detail = "尚未连续到位"
        while True:
            self.update()
            w.cycle()
            sample = w.joint_sample
            q = np.array([fb.position for fb in sample.feedback])
            v = np.array([fb.velocity for fb in sample.feedback])
            now = sample.sampled_at
            if np.all(abs(q - goals) <= tolerances):
                if stable_since is None:
                    stable_since = previous = now
                    low, high = q.copy(), q.copy()
                    speed_squared_time = np.zeros(6)
                np.minimum(low, q, out=low)
                np.maximum(high, q, out=high)
                speed_squared_time += v * v * (now - previous)
                previous = now
                duration = now - stable_since
                if duration >= cfg.settle_time:
                    # 窗口内每轴均须到位、低速且编码器波动有界。交接当拍再核对瞬时速度。
                    rms = np.sqrt(speed_squared_time / duration)
                    span = high - low
                    if (np.all(rms <= cfg.still_speed)
                            and np.all(span <= cfg.pv_span)
                            and np.all(abs(v) <= cfg.still_speed)):
                        dh = q / Robot_UR.ratio
                        error = abs(dh - target)
                        axis = int(error.argmax())
                        w.report(f"PV 邻域内六轴已停稳，最大目标角差 J{axis + 1} {degrees(error[axis]):.2f}°")
                        return tuple(dh)
                    window_detail = (f"最近到位窗口最大 RMS 速度 J{rms.argmax() + 1} {degrees(rms.max()):.2f}°/s，"
                                     f"最大角度波动 J{span.argmax() + 1} {degrees(span.max()):.2f}°")
                    stable_since = None
            else:
                stable_since = None
            if perf_counter() >= deadline:
                detail = "，".join(f"J{n} {degrees(err):+.2f}°/{degrees(speed):+.2f}°/s"
                                  for n, (err, speed) in enumerate(zip((q - goals) / Robot_UR.ratio,
                                                                       v / Robot_UR.ratio), 1))
                raise ScanStopped(f"六轴 PV 到位或停稳超时，{window_detail}，末拍角差/速度：{detail}")

    def sweep(self, node):
        w, plan = self.worker, self.plan
        i = node - 1
        center = np.array(plan.center)
        rows = []
        settled_q = None
        for sign in (1, -1):
            start_q = self.position_pv(center, starting_axis=node)
            sample = w.joint_sample
            if sign == 1:
                # 正反向共用从首侧 PV 实测停稳姿态算出的带倍率基准。
                base = w.arm_model.motor_gravity(np.array(start_q), w.gravity_data)[i] * w.gravity_gain[i] * Robot_UR.ratio[i]
            w.report(f"J{node} {sign:+d} 向扫力矩，起点 {degrees(start_q[i]):+.3f}°，"
                     f"基准 {base:+.3f} N·m（关节侧），PV 持位反馈 {sample.feedback[i].torque:+.3f} N·m（电机侧）")
            self.update()
            drive = w.drive = SweepDrive(node, sign, base, start_q, plan, self.settings, w.bus.motors[node], settled_q)
            w.change_running_mode((node,), 1)
            while drive.result is None and not drive.overspeed_stop:
                self.update()
                w.cycle()
            velocity = degrees(w.bus.motors[node].feedback.velocity / Robot_UR.ratio[i])
            self.lock_measured_axis()
            if drive.result is None:
                w.report(f"J{node} {sign:+d} 向超速 {velocity:+.2f}°/s，已锁回 PV。"
                         "此方向缺少有效启动点，继续采集")
                continue
            settled_q = drive.start_q
            rows.append(drive.result)
            reason = "超速锁回，采用超速前的同向启动点" if drive.overspeed_stop else "确认启动"
            w.report(f"J{node} {sign:+d} 向{reason}，关节侧指令 {drive.result[-1]:+.3f} N·m，"
                     f"电机反馈 {drive.result[-2]:+.3f} N·m，已锁回 PV")
        if len(rows) != 2:
            w.report(f"J{node} 有效方向 {len(rows)}/2，本轴待补采")
            return []
        midpoint = (rows[0][-1] + rows[1][-1]) / 2
        return [(*row, midpoint) for row in rows]

    def lock_measured_axis(self):
        w = self.worker
        node = w.drive.node
        # 直接锁存触发拍的原始电机角。模式写入和回读期间其余五轴继续发送原 PV 目标。
        feedback = w.bus.motors[node].feedback
        w.phase = "PV 实测位置持位"
        w.drive = None
        w.change_mode_from_feedback(2, {node: feedback})


def capture_gravity(worker, plans, cancelled, completed_axis, settings=None, gains=None, trace_paths=None):
    settings = settings or worker.settings
    if not worker.state.can_tune and not worker.can_start_pv(worker.state):
        worker.report("开始采集前须完成六轴模式及使能状态回读")
        return
    try:
        settings.validate()
        for number, plan in plans:
            plan.validate(worker.bus.motors, settings)
    except ValueError as error:
        worker.report(f"采集参数无效：{error}")
        return
    worker.settings = settings
    worker.speed_limit = settings.pv_speed
    if gains is not None:
        worker.gravity_gain = gains
    if cancelled.is_set():
        worker.report("采集已取消")
        return
    try:
        if not worker.state.can_tune:
            initial = [worker.status(n, verbose=False) for n in range(1, 7)]
            if any(abs(f.velocity) > settings.still_speed for f in initial):
                worker.report("六轴尚未停稳，未启动 PV 采集")
                return
            before = [f.position for f in initial]
            worker.start_pv()
            change = max(abs(f.position - q) for f, q in zip(worker.joint_sample.feedback, before))
            if change > settings.enable_error:
                raise ScanStopped(f"使能交接角差 {degrees(change):.2f}° 超出设定值")
        missing = []
        for number, plan in plans:
            capture = Capture(worker, plan, settings, cancelled)
            label = f"姿态 P{number:02d}（{ROLE_NAMES[plan.role]}）"
            with worker.record_pose(trace_paths[number] if trace_paths else None, plan):
                worker.report(f"{label}　六轴 PV 正在同步前往中心")
                center = np.array(plan.center)
                for node in plan.axes:
                    rows = capture.sweep(node)
                    if rows:
                        completed_axis(number, node, plan.role, rows)
                    else:
                        missing.append(f"P{number:02d}/J{node}")
                worker.report(f"{label}　双向扫力矩结束，六轴 PV 返回中心")
                capture.position_pv(center)
        summary = f"待补采 {', '.join(missing)}" if missing else f"{len(plans)} 个姿态的所选轴均已采齐"
        worker.report(f"重力采集流程结束，{summary}，六轴在最后一个中心 PV 持位")
    except ScanStopped as error:
        if worker.drive is not None:
            capture.lock_measured_axis()
        worker.hold_other_axes(None, latch_pv=True)
        worker.report(f"{error}，六轴已按实测位置 PV 持位")
    finally:
        worker.drive = None
