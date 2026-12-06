"""将保留的 200 Hz 短窗 GRU 导出为主端 CPU 推理图，权重及归一化尺度均来自检查点。"""

from pathlib import Path

import torch

from . import atomic_output
from .model import FRAME_DIM, TorqueEstimator


def main():
    folder = Path(__file__).resolve().parent
    stem = "gravity_residual_udp_200hz"
    estimator = TorqueEstimator(folder / "checkpoints" / f"{stem}.pt")
    if (estimator.rate_hz, estimator.window_size, estimator.reference_fields) != (
            200, 49, ("q_source", "qd_source")):
        raise ValueError("主端部署需要 200 Hz、49 帧的 UDP 源目标权重")
    with atomic_output(folder.parent / "config" / f"{stem}.onnx", "xb") as output:
        torch.onnx.export(estimator.model, torch.zeros(1, 49, FRAME_DIM), output,
                          input_names=["frames"], output_names=["free_residual_nm"],
                          opset_version=17, dynamo=False)


if __name__ == "__main__":
    main()
