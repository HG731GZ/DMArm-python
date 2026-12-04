"""六轴近零速运动判向、起动助力和逐轴参数保存。"""

from dataclasses import asdict, dataclass
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np

from dmarm.canfd.DMMotor import LIMITS, MOTOR_MODELS
from dmarm.canfd.PositionVelocity import position_code_delta
from .Robot_UR import Robot_UR


def smooth_weight(fraction):
    """把归一化行程或速度映射到 0～1，两端斜率为零。"""
    x = min(1.0, max(0.0, fraction))
    return x * x * (3.0 - 2.0 * x)


@dataclass(frozen=True)
class JointFriction:
    stiction_nm: float
    min_speed_rad_s: float
    max_speed_rad_s: float
    reversal_gain: float = 1.0  # 旧参数文件没有此项时沿用原低速力矩。
    start_travel_rad: float = 0.010  # 旧参数文件沿用原先六轴共用的起动退出角位移，单位 rad。
    position_deadband_codes: int = 2  # 停稳点或同向极值两侧的位置死区半宽，单位为原始位置码。
    micro_assist_ratio: float = 0.25  # 位置微动助力上限占本轴 Tₛ 的比例。
    reversal_confirm_ms: int = 8  # 运动中只超出反向死区一码时的确认时长，单位 ms。

    def validate(self, node):
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError(f"J{node} 摩擦参数须为非负有限数")
        if self.start_travel_rad <= 0:
            raise ValueError(f"J{node} 起动退出角位移须大于 0 rad")
        if type(self.position_deadband_codes) is not int or self.position_deadband_codes > 32767:
            raise ValueError(f"J{node} 位置死区半宽须为 0～32767 的整数码")
        if type(self.reversal_confirm_ms) is not int or self.reversal_confirm_ms > 2_147_483_647:
            raise ValueError(f"J{node} 一码折返确认时间须为非负的 32 位整数，单位 ms")
        if self.micro_assist_ratio > 1:
            raise ValueError(f"J{node} 微动助力占比须在 0～1 之间")
        _, speed_limit, torque_limit = LIMITS[MOTOR_MODELS[node - 1]]
        if not self.min_speed_rad_s < self.max_speed_rad_s <= speed_limit:
            raise ValueError(f"J{node} 速度窗口须满足 0 ≤ 下限 < 上限 ≤ {speed_limit:g} rad/s")
        if max(self.stiction_nm, self.stiction_nm * self.reversal_gain) > torque_limit:
            raise ValueError(f"J{node} 起动力矩及乘换向倍率后的力矩均须 ≤ {torque_limit:g} N·m")

    @property
    def speed_edge_rad_s(self):
        """速度窗两端的过渡带宽，也用作确认减速的速度回差。"""
        return 0.1 * (self.max_speed_rad_s - self.min_speed_rad_s)


class FrictionDecision(NamedTuple):
    """调试轴当拍的参数和判定，位置参考取自本次判向之前。"""

    params: JointFriction
    position_event: str
    assist_event: str
    position_dh_code: int | None = None
    reference_before_dh_code: int | None = None
    delta_codes: int | None = None
    quiet_us: int | None = None
    start_armed: int | None = None
    pending_direction: int | None = None
    direction: int | None = None
    speed_in_noise_band: int | None = None
    peak_speed_rad_s: float | None = None
    assist_gain: float = 0.0
    assist_velocity_rad_s: float | None = None
    speed_engaged: int | None = None


class FrictionSettings:
    """保存界面提交的六轴参数，以及常规运行和单轴调参各自的补偿开关。"""

    def __init__(self, path):
        self.path = Path(path)
        self.enabled = False  # 主窗口的常规运行开关，打开调参窗口时关闭。
        self.tuning_enabled = False  # 调试轴交接时开启，随后由调参窗口复选框控制。
        with self.path.open(encoding="utf-8") as source:
            records = json.load(source)
        keys = tuple(f"J{i}" for i in range(1, 7))
        if not isinstance(records, dict) or records.keys() != set(keys):
            raise ValueError("摩擦参数文件须包含 J1～J6 六组参数")
        axes = []
        for node, key in enumerate(keys, 1):
            params = records[key]
            if not isinstance(params, dict):
                raise ValueError(f"{key} 摩擦参数须为 JSON 对象")
            # 旧调参文件保留起动参数，两个已取消的随速字段在下次保存时自然移除。
            params.pop("velocity_gain_nm_s_per_rad", None)
            params.pop("velocity_limit_nm", None)
            try:
                axis = JointFriction(**params)
            except TypeError as error:
                raise ValueError(f"{key} 摩擦参数字段错误：{error}") from error
            axis.validate(node)
            axes.append(axis)
        self.axes = tuple(axes)

    def save_axis(self, node, axis):
        axis.validate(node)
        index = node - 1
        if self.axes[index] == axis:
            return
        axes = self.axes[:index] + (axis,) + self.axes[index + 1:]
        records = {f"J{i}": asdict(value) for i, value in enumerate(axes, 1)}
        data = json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        # 同目录原子替换成功后才交给控制线程，写盘失败时继续使用原参数。
        temp = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=self.path.parent,
                                  prefix=self.path.name + ".", suffix=".tmp", delete=False)
        try:
            with temp:
                temp.write(data)
                temp.flush()
                os.fsync(temp.fileno())
            os.replace(temp.name, self.path)
        finally:
            Path(temp.name).unlink(missing_ok=True)
        self.axes = axes


@dataclass
class StartAssist:
    """一次起动共用的行程、速度峰值和力矩倍率，从确认位置起算。"""

    origin_code: int
    excess_codes: int  # 确认当拍超出死区边界的净位移幅值。
    reversing: bool
    last_advance_us: int
    peak_speed: float = 0.0
    progress: float = 0.0
    gain: float = 0.0
    result: str = ""
    recent_velocities: tuple[float, float] = (0.0, 0.0)
    filtered_velocity: float = 0.0
    speed_engaged: bool = False

    def update_gain(self, axis, travel_codes, retreat_excess_codes, rad_per_code, directed_speed, speed_in_noise_band,
                    max_gain_step):
        """按同向行程混合位置和速度助力，完整接管后才按减速退出。"""
        # 每次起动独立取最近三条新反馈的中值，噪声带内按零计，保留反向速度的符号。
        trusted_velocity = 0.0 if speed_in_noise_band else directed_speed
        older, previous = self.recent_velocities
        self.filtered_velocity = median((older, previous, trusted_velocity))
        self.recent_velocities = previous, trusted_velocity
        if max(self.peak_speed, abs(directed_speed)) >= axis.max_speed_rad_s:
            self.result = "达到速度上限"
            return False
        speed = max(0.0, self.filtered_velocity)
        edge = axis.speed_edge_rad_s
        blend = 0.0
        if travel_codes > 0:
            blend = smooth_weight((speed - axis.min_speed_rad_s) / edge)
            if not self.speed_engaged and retreat_excess_codes <= 0 and speed >= axis.min_speed_rad_s + edge:
                # 从完整接管这一拍重新积累峰值，以前的速度跳码不能触发减速退出。
                self.speed_engaged = True
                self.peak_speed = speed
        self.peak_speed = max(self.peak_speed, speed)
        travel_fraction = travel_codes * rad_per_code / axis.start_travel_rad
        if travel_fraction >= 1:
            self.result = "达到退出角位移"
            return False
        self.progress = max(self.progress, travel_fraction)
        if self.speed_engaged:
            if speed <= axis.min_speed_rad_s:
                self.result = "速度回落到窗口下限"
                return False
            self.progress = max(self.progress, (self.peak_speed - speed) / edge)
            if self.progress >= 1:
                self.result = "从峰值减速达到回差"
                return False

        # 从死区边界算起，再走半宽加一码时微动权重达到 1。换向倍率仅作用于速度项。
        remaining = smooth_weight(1.0 - self.progress)
        micro_travel = (self.excess_codes + travel_codes) / (axis.position_deadband_codes + 1)
        micro = axis.micro_assist_ratio * smooth_weight(micro_travel)
        speed_gain = 1.0 + (axis.reversal_gain - 1.0) * remaining if self.reversing else 1.0
        target = ((1.0 - blend) * micro + blend * speed_gain) * remaining
        target *= smooth_weight((axis.max_speed_rad_s - speed) / edge)
        # 单个速度码可能跨过部分交接带。限制倍率的上升斜率，撤力沿用本拍退出条件。
        self.result = "计算助力"
        if self.filtered_velocity < 0 or axis.stiction_nm == 0:
            target = 0.0
            self.result = "基础力矩为零" if axis.stiction_nm == 0 else "速度反向"
        elif retreat_excess_codes >= 2:
            target = 0.0
            self.result = "明显回撤暂停助力"
        elif retreat_excess_codes == 1:
            # 边界回跳先按上升斜率回落，保留同一次起动的行程、峰值与无进展时限。
            target = min(target, max(0.0, self.gain - max_gain_step))
            self.result = "折返待确认降力"
        self.gain = min(target, self.gain + max_gain_step)
        return True


class JointMotion:
    """按本轴的新反馈帧，从停稳位置判起动，从同向极值判折返。"""

    def __init__(self, code, stamp_us, deadband_codes):
        self.position = self.reference = self.quiet_position = code
        self.stamp_us = stamp_us
        self.quiet_since_us = stamp_us
        self.deadband_codes = deadband_codes
        self.direction = self.pending_direction = 0
        self.pending_since_us = stamp_us
        self.pending_peak_velocity = 0.0
        self.start_armed = False
        self.start: StartAssist | None = None

    def at_rest(self, moving, rest_time_us):
        """从最近一次位置越界或推进同向极值的反馈帧起计时。"""
        if moving or abs(self.position - self.quiet_position) > self.deadband_codes:
            self.quiet_since_us = self.stamp_us
            self.quiet_position = self.position
        return self.stamp_us - self.quiet_since_us >= rest_time_us

    def update_direction(self, velocity, speed_in_noise_band, rest_time_us, reversal_confirm_ms):
        travel = self.position - self.reference
        advancing = not self.start_armed and self.direction * travel > 0
        if advancing:
            self.reference = self.position
            travel = 0
            if self.start is not None:
                self.start.last_advance_us = self.stamp_us
        excess = abs(travel) - self.deadband_codes
        candidate = 0
        if excess > 0:
            candidate = 1 if travel > 0 else -1
        entering = candidate != 0 and candidate != self.pending_direction
        settled = self.at_rest(advancing or entering, rest_time_us)

        # 保留候选期的同向峰值，候选期内已越过速度上限的起动也直接退出。
        if self.pending_peak_velocity * travel <= 0:
            self.pending_peak_velocity = 0.0
        if not speed_in_noise_band and travel * velocity > 0 and abs(velocity) > abs(self.pending_peak_velocity):
            self.pending_peak_velocity = velocity
        if candidate and (self.start_armed or not settled):
            reversing = candidate == -self.direction
            moving_reversal = reversing and not self.start_armed
            if entering:
                self.pending_direction = candidate
                self.pending_since_us = self.stamp_us
                return "折返待确认" if moving_reversal else "首次越界"
            # 停稳起步只需两帧。运动中，反向边界外一码须持续到时，深一格可直接确认。
            if moving_reversal and excess == 1 and self.stamp_us - self.pending_since_us < reversal_confirm_ms * 1000:
                return "折返待确认"
            if self.start_armed or reversing:
                self.start = StartAssist(self.position, excess, reversing,
                                         self.stamp_us, abs(self.pending_peak_velocity))
                event = "确认换向" if reversing else "确认起步"
            else:
                event = "确认方向但尚未停稳"
            # 接入已在运动的轴时只记方向，从下次停稳起步或折返开始助力。
            self.direction = candidate
            self.reference = self.position
            self.pending_peak_velocity = 0.0
            self.start_armed = False
        elif settled:
            event = "停稳待起动"
            if not self.start_armed:
                self.start_armed = True
                self.reference = self.position
                self.start = None
            self.pending_peak_velocity = 0.0
        elif self.pending_direction and self.start is not None:
            event = "折返候选消退"
        else:
            event = "推进同向极值" if advancing else "死区内"
        self.pending_direction = 0
        return event

    def observe(self, code, stamp_us, velocity, speed_in_noise_band, axis, rad_per_code, rest_time_us, rise_time_us):
        interval_us = stamp_us - self.stamp_us
        self.stamp_us = stamp_us
        self.position += position_code_delta(code, self.position)
        previous_start = self.start
        position_event = self.update_direction(velocity, speed_in_noise_band, rest_time_us, axis.reversal_confirm_ms)
        start = self.start
        if start is None:
            return position_event, "位置重新停稳" if previous_start is not None else "未启动", previous_start
        travel_codes = self.direction * (self.reference - start.origin_code)
        retreat_excess_codes = self.direction * (self.reference - self.position) - self.deadband_codes
        if stamp_us - start.last_advance_us >= rest_time_us:
            self.start = None
            return position_event, "同向位移超时", start
        if not start.update_gain(axis, travel_codes, retreat_excess_codes, rad_per_code, self.direction * velocity,
                                 speed_in_noise_band, interval_us / rise_time_us):
            self.start = None
        # 当拍可能已经撤力，日志仍须取得参与此次判定的中值速度和接管状态。
        return position_event, start.result, start

    @property
    def stiction_gain(self):
        return self.start.gain if self.start is not None else 0.0


class FrictionCompensation:
    def __init__(self, settings, *, rest_time_s, rise_time_s, rest_code_ranges):
        if not all(isfinite(v) and v > 0 for v in (rest_time_s, rise_time_s)):
            raise ValueError("摩擦停稳时间和助力上升时间须为正的有限秒数")
        self.settings = settings
        self.rest_time_us = rest_time_s * 1e6
        self.rise_time_us = rise_time_s * 1e6
        self.rest_code_ranges = rest_code_ranges
        self.motion = [None] * len(settings.axes)
        self.joint_torques = (0.0,) * len(self.motion)
        self.tuning_decision: FrictionDecision | None = None

    def reset(self):
        self.tuning_decision = None
        if any(self.motion):
            self.motion = [None] * len(self.motion)
            self.joint_torques = (0.0,) * len(self.motion)

    def motor_torques(self, motors, tuning_axis=None, *, force_torque=None):
        """用本拍原始位置码和电机回读量程计算 MIT 关节助力，返回电机侧力矩。"""
        axes = self.settings.axes
        torques = [0.0] * len(axes)
        indices = range(len(axes)) if tuning_axis is None else (tuning_axis - 1,)
        for i in indices:
            motor = motors[i + 1]
            if motor.mode != 1:
                self.motion[i] = None
                continue
            fb = motor.feedback
            ratio = Robot_UR.ratio[i]
            # 位置保留整数码，取 DH 正向。退出行程按本机回读的角度量程折算。
            code = fb.position_code if ratio > 0 else -fb.position_code
            velocity = fb.velocity / ratio
            axis = axes[i]
            low, high = self.rest_code_ranges[i]
            # 速度噪声带用于助力的速度峰值及反向读数筛选，高速位置估速仍受速度上限约束。
            speed_in_noise_band = low <= fb.velocity_code <= high and abs(velocity) < axis.max_speed_rad_s
            stamp_us = fb.rx_timestamp_us
            motion = self.motion[i]
            reference = motion.reference if motion is not None else code
            if (motion is None or motion.deadband_codes != axis.position_deadband_codes
                    or not 0 <= stamp_us - motion.stamp_us <= self.rest_time_us):
                if motion is None:
                    position_event = "建立参考"
                elif motion.deadband_codes != axis.position_deadband_codes:
                    position_event = "死区变更重建参考"
                else:
                    position_event = "反馈时间中断重建参考"
                reference = code
                assist_event, observed_start = "等待停稳", None
                motion = self.motion[i] = JointMotion(code, stamp_us, axis.position_deadband_codes)
            elif stamp_us != motion.stamp_us:
                position_event, assist_event, observed_start = motion.observe(
                    code, stamp_us, velocity, speed_in_noise_band, axis,
                    motor.rad_per_position_code / abs(ratio), self.rest_time_us, self.rise_time_us)
            else:
                position_event, assist_event = "重复反馈", "沿用上拍"
                observed_start = motion.start
            # 阻抗是当拍实际使用的电机侧力矩。即使速度为零或反馈帧重复，也须立即撤去对抗助力。
            if force_torque is not None and force_torque[i] * ratio * motion.direction < 0:
                if motion.start is not None:
                    assist_event = "反向阻抗撤力"
                motion.start = None
            torques[i] = motion.direction * axis.stiction_nm * motion.stiction_gain
            if tuning_axis is not None:
                peak = observed_start.peak_speed if observed_start is not None else abs(motion.pending_peak_velocity)
                self.tuning_decision = FrictionDecision(
                    axis, position_event, assist_event, motion.position, reference, motion.position - reference,
                    stamp_us - motion.quiet_since_us, int(motion.start_armed), motion.pending_direction,
                    motion.direction, int(speed_in_noise_band), peak, motion.stiction_gain,
                    observed_start.filtered_velocity if observed_start is not None else None,
                    int(observed_start.speed_engaged) if observed_start is not None else None)
        self.joint_torques = tuple(torques)
        return np.asarray(self.joint_torques) / Robot_UR.ratio
