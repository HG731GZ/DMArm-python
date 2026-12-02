"""按姿态表恢复会话，依据各次已发布的单轴 CSV 恢复进度。"""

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


def pose_history(directory, number, role, prefix="onset"):
    """按轴恢复采集结果，中断的整姿态重采保留上一组完整结果。"""
    selected = {}
    count = 0
    for attempt in sorted((directory / f"P{number:02d}").glob("*/")):
        saved = {n: path for n in MEASURE_AXES if (path := attempt / f"{prefix}_J{n}_{role}.csv").is_file()}
        if len(saved) == len(MEASURE_AXES):
            selected = saved
            count = len(saved)
            continue
        if prefix == "scan":
            count = len(saved)
            continue
        metadata = attempt / "parameters.json"
        partial_run = False
        if metadata.is_file():
            axes = json.loads(metadata.read_text(encoding="utf-8"))["axes"]
            if set(MEASURE_AXES).isdisjoint(axes):
                continue
            partial_run = not set(MEASURE_AXES).issubset(axes)
        count = len(saved)
        if partial_run or len(selected) < len(MEASURE_AXES):
            selected.update(saved)
            count = len(selected)
    if len(selected) == len(MEASURE_AXES):
        return [selected[n] for n in MEASURE_AXES], count
    return [], count


def fit_files(directory):
    manifest = directory / "poses.json"
    if not manifest.exists():
        return [p for prefix in ("onset", "scan") for p in directory.glob(f"{prefix}_*.csv")
                if "_J6_" not in p.name]
    files = []
    prefix = "onset" if any(p for p in directory.glob("P*/*/onset_*.csv") if "_J6_" not in p.name) else "scan"
    for number, pose in enumerate(read_poses(manifest), 1):
        complete, _ = pose_history(directory, number, pose.role, prefix)
        files.extend(complete)
    return files
