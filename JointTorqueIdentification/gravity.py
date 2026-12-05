"""从端 UR5e 和固定夹钳的关节抗重力矩，支持单帧和整段轨迹。"""

from math import cos, pi, sin

import numpy as np

from . import AXES


# UR 官方标准 DH 表，各行依次为 a（m）、d（m）、α（rad）、质量（kg）及本节 DH 系质心（m）。
# https://www.universal-robots.com/developer/hardware-and-motion/robot-motion-dh-parameters/
UR5E_LINKS = (
    (0.0,     0.1625,  pi / 2, 3.761, (0.0,    -0.02561,  0.00193)),
    (-0.425,  0.0,     0.0,    8.058, (0.2125,  0.0,      0.11336)),
    (-0.3922, 0.0,     0.0,    2.846, (0.15,    0.0,      0.0265)),
    (0.0,     0.1333,  pi / 2, 1.370, (0.0,    -0.0018,   0.01634)),
    (0.0,     0.0997, -pi / 2, 1.300, (0.0,     0.0018,   0.01634)),
    (0.0,     0.0996,  0.0,    0.365, (0.0,     0.0,     -0.001159)),
)
GRAVITY_BASE_M_S2 = (0.0, 0.0, -9.81)  # 基座 Z 轴向上时的物理重力加速度
GRIPPER_MASS_KG = 1.120
GRIPPER_COM_M = (0.008, -0.005, 0.046)  # 夹钳质心在法兰坐标系中的位置
GRIPPER_INERTIA_KG_M2 = (0.001859, 0.001859, 0.001859, 0.0, 0.0, 0.0)

# 检查点保存建模参数。质心处惯量按 UR 的 xx、yy、zz、xy、xz、yz 顺序记录，静力计算只用质量和质心。
GRAVITY_PARAMETERS = {
    "ur5e_standard_dh_links": UR5E_LINKS,
    "gravity_base_m_s2": GRAVITY_BASE_M_S2,
    "gripper_mass_kg": GRIPPER_MASS_KG,
    "gripper_com_flange_m": GRIPPER_COM_M,
    "gripper_inertia_at_com_kg_m2": GRIPPER_INERTIA_KG_M2,
}


def gravity_torque(q) -> np.ndarray:
    """按实际关节角（rad）计算各轴抵消重力所需的电机力矩（N·m），末维为 J1～J6。"""
    q = np.asarray(q, dtype=np.float64)
    if q.shape[-1:] != (AXES,):
        raise ValueError("关节角末维必须是 J1～J6")
    transform = np.broadcast_to(np.eye(4), (*q.shape[:-1], 4, 4))
    rotate_z = transform.copy()
    origins, axes, first_moments = [], [], []
    for joint, (a, d, alpha, mass, com) in enumerate(UR5E_LINKS):
        # 标准 DH 的转动轴是上一坐标系的 Z 轴，质心在转动后的连杆坐标系中给出。
        origins.append(transform[..., :3, 3])
        axes.append(transform[..., :3, 2])
        c, s = np.cos(q[..., joint]), np.sin(q[..., joint])
        rotate_z[..., 0, 0] = rotate_z[..., 1, 1] = c
        rotate_z[..., 1, 0] = s
        rotate_z[..., 0, 1] = -s
        fixed = np.array(((1, 0, 0, a), (0, cos(alpha), -sin(alpha), 0),
                          (0, sin(alpha), cos(alpha), d), (0, 0, 0, 1)))
        transform = transform @ rotate_z @ fixed
        center = transform[..., :3, 3] + transform[..., :3, :3] @ com
        first_moments.append(mass * center)

    mass = GRIPPER_MASS_KG
    moment = mass * (transform[..., :3, 3] + transform[..., :3, :3] @ GRIPPER_COM_M)
    upward = -np.asarray(GRAVITY_BASE_M_S2)
    torque = np.empty_like(q)
    for joint in reversed(range(AXES)):
        # 累加该轴下游所有质量的一阶矩，再将抗重力对关节原点的力矩投影到转轴。
        mass += UR5E_LINKS[joint][3]
        moment += first_moments[joint]
        about_joint = np.cross(moment - mass * origins[joint], upward)
        torque[..., joint] = np.sum(axes[joint] * about_joint, axis=-1)
    return torque
