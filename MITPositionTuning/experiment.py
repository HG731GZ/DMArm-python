"""调参增益、遥操作日志的连续 DH 轨迹和已确认的实验记录。"""

from array import array
import csv
from dataclasses import dataclass, field
import json
from math import isfinite, tau
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from dmarm.canfd.CanWorker import JOINTS
from dmarm.control.Robot_UR import Robot_UR


@dataclass(frozen=True)
class Gains:
    kp: tuple
    kd: tuple

    def __post_init__(self):
        for name, values, limit in (("Kp", self.kp, 500), ("Kd", self.kd, 5)):
            if len(values) != 6 or not all(isfinite(v) and 0 <= v <= limit for v in values):
                raise ValueError(f"{name} 需要 J1～J6 各一个 0～{limit} 的有限数值")

    @classmethod
    def load(cls, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        try:
            return cls(tuple(data["kp_nm_per_rad"]), tuple(data["kd_nm_s_per_rad"]))
        except (KeyError, TypeError) as error:
            raise ValueError("增益文件需要 kp_nm_per_rad 和 kd_nm_s_per_rad 两组六轴数值") from error

    def save(self, path):
        data = {"kp_nm_per_rad": self.kp, "kd_nm_s_per_rad": self.kd}
        temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        try:
            with temp:
                temp.write(json.dumps(data, indent=2, allow_nan=False) + "\n")
            Path(temp.name).replace(path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


@dataclass(frozen=True)
class Trajectory:
    name: str
    time: np.ndarray
    position: np.ndarray
    slope: np.ndarray

    @classmethod
    def load(cls, path, side):
        """保留记录的实际间隔。允许所选端在文件头尾缺席，禁止跨缺帧段插值。"""
        label = {"master": "主端", "slave": "从端"}[side]
        fields = ("elapsed_s", *(f"{side}_j{n}_q_rad" for n in JOINTS))
        times, positions = [], []
        missing_at = None
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream)
            header = next(rows, [])
            missing = [name for name in fields if name not in header]
            if missing:
                raise ValueError(f"日志缺少列 {', '.join(missing)}")
            clock, *axes = (header.index(name) for name in fields)
            for row in rows:
                try:
                    cells = [row[i] for i in axes]
                    if all(v == "NULL" for v in cells):
                        if times and missing_at is None:
                            missing_at = rows.line_num
                        continue
                    t, q = float(row[clock]), tuple(map(float, cells))
                except (IndexError, ValueError) as error:
                    raise ValueError(f"日志第 {rows.line_num} 行需要时间和六个完整的{label}关节角") from error
                if missing_at is not None:
                    raise ValueError(f"第 {missing_at} 行起的{label}轨迹中断，请选取连续记录段")
                if not isfinite(t) or not all(map(isfinite, q)) or (times and t <= times[-1]):
                    raise ValueError(f"第 {rows.line_num} 行的关节角须有限，elapsed_s 须有限且严格递增")
                times.append(t)
                positions.append(q)
        if len(times) < 2:
            raise ValueError(f"至少需要两行完整的{label}六轴姿态")
        time = np.asarray(times) - times[0]
        position = np.unwrap(positions, axis=0)
        slope = np.diff(position, axis=0) / np.diff(time)[:, None]
        return cls(f"{path.name} · {label}", time, position, slope)

    def prepare(self, current, rate, motors):
        """整段选用距实测起点最近的同一圈，移动前核对实际 Pmax 和倍速后的 Vmax。"""
        if not isfinite(rate) or rate <= 0:
            raise ValueError("播放倍速须为正数")
        shift = tau * np.rint((current - self.position[0]) / tau)
        lower = (self.position.min(axis=0) + shift) * Robot_UR.ratio
        upper = (self.position.max(axis=0) + shift) * Robot_UR.ratio
        speed = np.max(np.abs(self.slope * Robot_UR.ratio), axis=0)
        for i, n in enumerate(JOINTS):
            motor = motors[n]
            if max(abs(lower[i]), abs(upper[i])) > motor.max_position:
                raise ValueError(f"J{n} 轨迹超出电机 ±{motor.max_position:g} rad，请调整起始摆位或日志")
            if speed[i] * rate > motor.max_velocity:
                raise ValueError(f"J{n} 回放速度超出 ±{motor.max_velocity:g} rad/s，"
                                 f"该轴允许的播放倍速上限为 {motor.max_velocity / speed[i]:.3f} ×")
        return shift

    def target(self, elapsed, rate, shift):
        t = elapsed * rate
        if t >= self.time[-1]:
            return self.position[-1] + shift, np.zeros(6)
        i = self.time.searchsorted(t, side="right") - 1
        return self.position[i] + shift + (t - self.time[i]) * self.slope[i], rate * self.slope[i]


@dataclass
class Trial:
    title: str
    gains: Gains
    started_at: float
    duration: float
    step_axis: int | None = None
    step_delta: float = 0.0
    samples: array = field(default_factory=lambda: array("d"))

    def record(self, stamp, target, measured, feedforward):
        self.samples.extend((stamp - self.started_at, *target, *measured, *feedforward))

    @property
    def data(self):
        """每行含经过秒数、六轴 DH 目标、六轴 DH 实测和电机侧重力前馈，PV 轴前馈为 NaN。"""
        return np.frombuffer(self.samples, dtype=np.float64).reshape(-1, 19)

    def uses_mit(self, node):
        return self.step_axis is None or self.step_axis == node

    def step_metrics(self):
        """返回方向归一的超调百分比和末 20% 时间窗的有符号平均误差（度）。"""
        data = self.data
        i = self.step_axis - 1
        target = data[-1, 1 + i]
        measured = data[:, 7 + i]
        overshoot = max(0., np.max(np.sign(self.step_delta) * (measured - target)))
        tail = data[:, 0] >= 0.8 * self.duration
        return 100 * overshoot / abs(self.step_delta), np.degrees(target - measured[tail].mean())

    def export(self, path):
        fields = ("target_dh_rad", "measured_dh_rad", "motor_gravity_ff_nm", "kp_nm_per_rad", "kd_nm_s_per_rad")
        gains = tuple(value if self.uses_mit(node) else np.nan
                      for values in (self.gains.kp, self.gains.kd) for node, value in zip(JOINTS, values))
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("elapsed_s", *(f"j{n}_{name}" for name in fields for n in JOINTS)))
            for row in self.data:
                writer.writerow((*row, *gains))
