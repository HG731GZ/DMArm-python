"""DMArm 主端程序与项目资源的根目录。"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
ARM_MODEL_DIR = PROJECT_DIR / "ur_master_arm_compact"
# 按是否接有末端示教器选择主端装配，配套 MJCF 与 URDF 同名。
ARM_MODEL_URDFS = {
    False: ARM_MODEL_DIR / "ur_master_arm_compact_dual_force_handle.urdf",
    True: ARM_MODEL_DIR / "ur_master_arm_compact.urdf",
}
