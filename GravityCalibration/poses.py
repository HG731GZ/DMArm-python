"""重力标定文件中的中心姿态，按文件顺序使用控制侧连续 DH 角。"""

from dataclasses import dataclass
import json
from math import isfinite

from dmarm import PROJECT_DIR


DEFAULT_POSE_FILE = PROJECT_DIR / "config" / "gravity_poses.json"
MEASURE_AXES = (2, 3, 4, 5)  # J6 随中心姿态定位，重力模型沿用 CAD。
ROLE_NAMES = {"fit": "拟合", "validation": "留出验证"}


@dataclass(frozen=True)
class CalibrationPose:
    role: str
    dh_deg: tuple[float, ...]


def read_poses(path):
    records = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError("姿态文件需要一个非空的 JSON 数组")
    poses = []
    for index, record in enumerate(records, 1):
        if not isinstance(record, dict) or record.get("role") not in ("fit", "validation"):
            raise ValueError(f"第 {index} 个姿态的 role 须为 fit 或 validation")
        angles = record.get("dh_deg")
        if (not isinstance(angles, list) or len(angles) != 6
                or not all(type(a) in (int, float) and isfinite(a) for a in angles)):
            raise ValueError(f"第 {index} 个姿态的 dh_deg 须为 J1～J6 的六个有限角度（°）")
        poses.append(CalibrationPose(record["role"], tuple(angles)))
    return tuple(poses)
