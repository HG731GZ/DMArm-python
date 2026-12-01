"""按姿态表恢复会话，依据同一趟已发布的五轴 CSV 判定采集完成。"""

from dataclasses import asdict
from datetime import datetime
import json

from .poses import MEASURE_AXES, read_poses


def timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def find_session(root, poses):
    for manifest in sorted(root.glob("*/poses.json"), reverse=True):
        if read_poses(manifest) == poses:
            return manifest.parent
    return None


def new_session(root, poses=()):
    directory = root / timestamp()
    directory.mkdir(parents=True)
    if poses:
        pending = directory / "poses.partial"
        pending.write_text(json.dumps([asdict(p) for p in poses], indent=2), encoding="utf-8")
        pending.rename(directory / "poses.json")
    return directory


def pose_history(directory, number, role):
    """返回最近一次完整采集的文件，以及最近一次尝试已落盘的轴数。"""
    latest_count = 0
    for index, attempt in enumerate(sorted((directory / f"P{number:02d}").glob("*/"), reverse=True)):
        files = [attempt / f"scan_J{axis}_{role}.csv" for axis in MEASURE_AXES]
        saved = [path for path in files if path.is_file()]
        if index == 0:
            latest_count = len(saved)
        if len(saved) == len(files):
            return saved, latest_count
    return [], latest_count


def fit_files(directory):
    manifest = directory / "poses.json"
    if not manifest.exists():
        return list(directory.glob("scan_*.csv"))
    files = []
    for number, pose in enumerate(read_poses(manifest), 1):
        complete, _ = pose_history(directory, number, pose.role)
        files.extend(complete)
    return files
