"""六轴 PV 定位、被测轴 MIT 往返和采集终止时的持位交接。"""

from time import perf_counter

import numpy as np

from dmarm.control.ArmController import ArmController
from dmarm.control.Robot_UR import Robot_UR
from .poses import ROLE_NAMES
from .sweep import AxisDeviation, ScanStopped, SweepDrive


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

    def position_pv(self, target, starting_axis=None):
        """使用连续角检查六轴实测位置和速度，持续到位后才允许下一段。"""
        w, cfg = self.worker, self.settings
        positions = ArmController.motor_targets(target)
        tolerances = dict.fromkeys(positions, cfg.position_tolerance)
        if starting_axis is not None:
            tolerances[starting_axis] = min(cfg.position_tolerance, self.plan.max_deviation)
        distance = max(abs(pos - w.bus.motors[n].feedback.position) for n, pos in positions.items())
        deadline = perf_counter() + 2 * distance / cfg.pv_speed + 5. + cfg.settle_time
        self.update()
        w.set_positions(positions)
        stable_since = None
        while True:
            self.update()
            w.cycle()
            sample = w.joint_sample
            settled = all(abs(fb.position - positions[n]) <= tolerances[n]
                          and abs(fb.velocity) <= cfg.still_speed for n, fb in enumerate(sample.feedback, 1))
            if settled:
                if stable_since is None:
                    stable_since = sample.sampled_at
                if sample.sampled_at - stable_since >= cfg.settle_time:
                    return
            else:
                stable_since = None
            if perf_counter() >= deadline:
                raise ScanStopped("六轴 PV 到位或停稳超时")

    def sweep(self, node):
        w = self.worker
        start = np.array(self.plan.center)
        start[node - 1] -= self.plan.half_span
        w.report(f"J{node} 正在以 PV 前往往返起点")
        self.position_pv(start, starting_axis=node)
        self.update()
        drive = w.drive = SweepDrive(node, self.plan, self.settings, w.bus.motors[node].output_limit)
        w.change_running_mode((node,), 1)
        w.report(f"J{node} 正在 MIT 低速往返，其余五轴 PV 持位")
        rows = []
        next_sample = 0.
        while not drive.finished:
            self.update()
            # 标定在工作线程指令内逐轮等待应用。相位、总指令和角度对应同一回包批次。
            w.cycle()
            sample = w.joint_sample
            stamp = sample.times[node - 1]
            if stamp >= next_sample:
                fb = sample.feedback[node - 1]
                q = tuple(f.position / r for f, r in zip(sample.feedback, Robot_UR.ratio))
                rows.append((w.bus.cycles, w.bus.confirmed.sequence, stamp - drive.started,
                             node, self.plan.role, *drive.phase, *q, fb.velocity / Robot_UR.ratio[node - 1],
                             w.commands[node], fb.torque))
                next_sample = stamp + 0.01
        self.lock_measured_axis()
        return rows

    def lock_measured_axis(self):
        w = self.worker
        node = w.drive.node
        # 直接锁存触发拍的原始电机角。模式写入和回读期间其余五轴继续发送原 PV 目标。
        feedback = w.bus.motors[node].feedback
        w.drive = None
        w.change_mode_from_feedback(2, {node: feedback})


def capture_gravity(worker, plans, cancelled, completed_axis):
    if not worker.state.can_tune:
        worker.report("重力标定需要六轴已使能并开始周期发送")
        return
    try:
        for number, plan in plans:
            plan.validate(worker.bus.motors, worker.settings)
    except ValueError as error:
        worker.report(f"姿态 {number} 无法采集：{error}")
        return
    try:
        for number, plan in plans:
            capture = Capture(worker, plan, worker.settings, cancelled)
            label = f"姿态 P{number:02d}（{ROLE_NAMES[plan.role]}）"
            worker.report(f"{label}　六轴 PV 正在前往中心")
            center = np.array(plan.center)
            capture.position_pv(center)
            for node in plan.axes:
                rows = capture.sweep(node)
                completed_axis(number, node, plan.role, rows)
            worker.report(f"{label}　往返采样结束，六轴 PV 返回中心")
            capture.position_pv(center)
        worker.report(f"重力采集完成，共 {len(plans)} 个姿态，六轴在最后一个中心 PV 持位")
    except AxisDeviation as error:
        worker.report(str(error))
        node = worker.drive.node
        capture.lock_measured_axis()
        worker.report(f"J{node} 已按触发拍实测角锁回 PV，偏差保护已中止本次采集。")
    except ScanStopped as error:
        if worker.drive is not None:
            capture.lock_measured_axis()
        worker.hold_other_axes(None, latch_pv=True)
        worker.report(f"{error}，六轴已按实测位置 PV 持位")
    finally:
        worker.drive = None
