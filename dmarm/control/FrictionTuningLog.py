"""逐拍记录摩擦调参使用的反馈、助力判定与提交指令，后台按轴写入 CSV。"""

import csv
from dataclasses import fields
from datetime import datetime
from itertools import chain
from operator import attrgetter
from queue import SimpleQueue
from threading import Thread
from time import time
from typing import NamedTuple

from dmarm.canfd.DMMotor import Feedback
from .FrictionCompensation import FrictionDecision, JointFriction
from .Robot_UR import Robot_UR


PARAM_COLUMNS = tuple(field.name for field in fields(JointFriction))
param_values = attrgetter(*PARAM_COLUMNS)
CSV_COLUMNS = (
    "time_unix_s", "elapsed_s", "axis", "input_can_cycle", "rx_timestamp_us",
    "position_code", "velocity_code", "frame_motor_velocity_rad_s", "selected_joint_velocity_rad_s",
    "assist_enabled", *FrictionDecision._fields[1:], "joint_assist_nm", "motor_target_nm",
    "mit_command_nm", "feedback_motor_nm", "submitted_seq", "confirmed_seq", *PARAM_COLUMNS,
)


class FrictionTuningSample(NamedTuple):
    node: int
    input_cycle: int
    feedback: Feedback
    enabled: bool
    decision: FrictionDecision
    joint_assist_nm: float
    motor_target_nm: float
    mit_command_nm: float

    def csv_values(self, submitted, confirmed):
        fb = self.feedback
        return (self.node, self.input_cycle, fb.rx_timestamp_us, fb.position_code, fb.velocity_code,
                fb.frame_velocity, fb.velocity / Robot_UR.ratio[self.node - 1], int(self.enabled),
                *self.decision[1:], self.joint_assist_nm, self.motor_target_nm, self.mit_command_nm,
                fb.torque, submitted, confirmed, *param_values(self.decision.params))


class FrictionTuningLog(Thread):
    _SHUTDOWN = object()

    def __init__(self, directory, report):
        super().__init__(name="DMArm-Friction-Log")
        self.directory = directory
        self.report = report
        self.samples = SimpleQueue()
        self.recording = False

    def record(self, sample, command, confirmed_seq):
        # 控制线程只提交不可变的本拍结果，磁盘写入和格式化均在日志线程执行。
        self.recording = True
        self.samples.put((time(), command.submitted_at, sample, command.sequence, confirmed_seq))

    def end_session(self):
        if self.recording:
            self.samples.put(None)
            self.recording = False

    def close(self):
        self.end_session()
        self.samples.put(self._SHUTDOWN)
        self.join()

    def run(self):
        for first in iter(self.samples.get, self._SHUTDOWN):
            remaining = iter(self.samples.get, None)
            wall_time, start, sample, _, _ = first
            stamp = datetime.fromtimestamp(wall_time).strftime("%Y%m%d_%H%M%S_%f")
            path = self.directory / f"J{sample.node}_{stamp}.csv"
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf-8-sig", newline="") as output:
                    writer = csv.writer(output)
                    writer.writerow(CSV_COLUMNS)
                    self.report(f"正在记录摩擦调参日志：{path.name}")
                    next_flush = start
                    for wall_time, submitted_at, sample, submitted, confirmed in chain((first,), remaining):
                        writer.writerow((wall_time, submitted_at - start, *sample.csv_values(submitted, confirmed)))
                        if submitted_at >= next_flush:
                            output.flush()
                            next_flush = submitted_at + 0.25
            except OSError as error:
                self.report(f"摩擦调参日志写入失败：{path}，{error}")
                # 丢弃此文件剩余的行，切轴后独立打开下一份日志。
                for _ in remaining:
                    pass
            else:
                self.report(f"摩擦调参日志已保存：{path.name}")
