"""按机器人时间逐帧回放从端日志，将理论电机力矩和两种方向的残差写入 CSV。"""

import argparse
import csv
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from JointTorqueIdentification import AXES, atomic_output
from JointTorqueIdentification.data import read_motor_segments
from JointTorqueIdentification.model import TorqueEstimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="含 sample.csv 的单轮轨迹或遥操作日志目录")
    parser.add_argument("--checkpoint", type=Path,
                        default=Path(__file__).resolve().parent / "checkpoints" / "gravity_residual_100hz.pt",
                        help="已训练的残差模型权重")
    parser.add_argument("--output", type=Path, required=True, help="预测结果 CSV 路径")
    args = parser.parse_args()

    estimator = TorqueEstimator(args.checkpoint)
    segments = read_motor_segments(args.run, estimator.rate_hz, estimator.window_size)
    fields = ("tau_current_nm", "tau_free_motor_nm", "tau_motor_minus_free_nm", "tau_environment_nm")
    count = 0
    with atomic_output(args.output, "x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["robot_timestamp_s", *(f"{field}_{j}" for field in fields for j in range(1, AXES + 1))])
        for times, frames in segments:
            estimator.reset()
            for stamp, frame in zip(times, frames):
                q, dq, qd, dqd, current = frame.reshape(5, AXES)
                result = estimator.update(q, dq, qd, dqd, current)
                if result is not None:
                    free_motor, motor_minus_free = result
                    writer.writerow([f"{stamp / 1e6:.6f}", *current, *free_motor,
                                     *motor_minus_free, *(-motor_minus_free)])
                    count += 1
    print(f"已写入 {count} 帧，{estimator.rate_hz} Hz，{args.output}")


if __name__ == "__main__":
    main()
