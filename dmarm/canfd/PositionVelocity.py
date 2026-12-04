"""在电机原始位置码上估计速度，并按回读的速度量程计算采信权重。"""

from math import isfinite, nan
from typing import NamedTuple


def position_code_delta(code, reference):
    """取两个 16 位位置码之间的有符号短程位移，跨量程边界时保持方向。"""
    return (code - reference + 32768) % 65536 - 32768


class VelocityFilterParameters(NamedTuple):
    acceleration_noise_ratio: float  # 连续白加速度谱密度与单帧位置测量方差之比，单位 s⁻³
    blend_start: float  # 开始混入位置估速的 |dq| / Vmax，无量纲
    blend_end: float  # 完全采用位置估速的 |dq| / Vmax，无量纲


class PositionVelocityFilter:
    """每台电机独立运行位置、速度两状态卡尔曼滤波，协方差以位置测量方差归一化。"""

    MAX_INTERVAL_US = 250_000  # 超过此帧间隔重新建立差分起点，单位 μs

    def __init__(self, parameters):
        if not (isfinite(parameters.acceleration_noise_ratio) and parameters.acceleration_noise_ratio > 0
                and 0 <= parameters.blend_start < parameters.blend_end <= 1):
            raise ValueError("位置估速的噪声比须为正的有限值，切换区间须在 0～1 内且起点小于终点")
        self.parameters = parameters
        self.reset()

    def reset(self):
        self.last_sample = None
        self.speed_codes_s = None

    def update(self, code, stamp_us, rad_per_code, vmax):
        """按同一节点相邻 CAN FD 帧的板卡时间更新，返回电机侧 dq（rad/s）和权重。"""
        previous = self.last_sample
        self.last_sample = code, stamp_us
        if previous is None or not 0 < stamp_us - previous[1] <= self.MAX_INTERVAL_US:
            self.speed_codes_s = None
            return nan, 0.0

        dt = (stamp_us - previous[1]) * 1e-6
        delta = position_code_delta(code, previous[0])
        noise = self.parameters.acceleration_noise_ratio
        if self.speed_codes_s is None:
            # 两帧建立初速。两次独立位置测量各贡献一份归一化方差。
            self.speed_codes_s = delta / dt
            self.offset_codes = 0.0
            self.p00, self.p01, self.p11 = 1.0, 1 / dt, 2 / dt**2 + noise * dt / 3
        else:
            # 恒速预测，连续白加速度的离散过程噪声随本帧实际 dt 积分。
            p00 = self.p00 + 2 * dt * self.p01 + dt**2 * self.p11 + noise * dt**3 / 3
            p01 = self.p01 + dt * self.p11 + noise * dt**2 / 2
            p11 = self.p11 + noise * dt
            inv_s = 1 / (p00 + 1)
            velocity_gain = p01 * inv_s
            # 位置状态以最近一次观测码为原点，无需累加多圈绝对位置。
            innovation = delta - (self.offset_codes + dt * self.speed_codes_s)
            self.offset_codes = -inv_s * innovation
            self.speed_codes_s += velocity_gain * innovation
            self.p00, self.p01, self.p11 = p00 * inv_s, velocity_gain, p11 - velocity_gain * p01

        dq = self.speed_codes_s * rad_per_code
        low, high = self.parameters.blend_start, self.parameters.blend_end
        fraction = min(1.0, max(0.0, (abs(dq) / vmax - low) / (high - low)))
        # 三次平滑插值使交接区两端的权重斜率均为零。
        return dq, fraction**2 * (3 - 2 * fraction)
