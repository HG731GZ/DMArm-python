"""从端六轴无负载力矩辨识。"""

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


AXES = 6
PERIOD_US = 5000  # UDP 推理采样周期，单位 μs
MAX_STATE_AGE_US = 20000  # 实际状态最大帧龄，单位 μs
MOTION_FIELDS = ("q_actual", "qd_actual", "q_ref", "qd_ref")


@contextmanager
def atomic_output(path: Path, mode: str, **options):
    """在目标目录以普通文件权限写入，成功后才替换上一次完整的权重或预测结果。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    stream = pending.open(mode, **options)
    try:
        with stream:
            yield stream
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
