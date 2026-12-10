"""使用从端无负载轨迹训练六轴扣重力残差模型，在 dmarm-torque 环境可直接运行。"""

import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from JointTorqueIdentification import AXES, atomic_output
from JointTorqueIdentification.data import read_run, window_dataset
from JointTorqueIdentification.gravity import GRAVITY_PARAMETERS, gravity_torque
from JointTorqueIdentification.master_archive import read_master_archive
from JointTorqueIdentification.model import TRAINING_TARGET, FreeSpaceTorqueNet


DATA_DIR = Path(__file__).resolve().parent / "traindata" / "空载"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
VALIDATION_RUNS = ("20261206_153218_411241360", "20261206_154554_447733715",
                   "20261206_155854_1032401736", "20261206_161148_349512409",
                   "20261210_133649_782480844")  # 原四轮和超限多轴 05 用于选权重
EVALUATION_RUNS = ("20261210_133748_686202612", "20261210_134209_307788764")  # 超限多轴 06、单轴 J4 独立评分
RATE_HZ = 200  # 主端回放节拍，Hz
HISTORY_MS = 240  # 窗口首末帧之间的时间，ms
HIDDEN_SIZE = 48  # 单层 GRU 隐藏单元数
BATCH_SIZE = 256  # 每次优化使用的窗口数
EPOCHS = 30  # 完整训练时遍历训练集的轮数
LEARNING_RATE = 0.001  # AdamW 学习率
SEED = 42  # 控制初始权重和训练窗口乱序


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="包含各轨迹轮次的日志目录")
    parser.add_argument("--val-runs", nargs="+", default=VALIDATION_RUNS, help="整轮留出的验证目录名")
    parser.add_argument("--eval-runs", nargs="*", help="仅用于独立评分的轮次，默认数据集自动留出两轮超限轨迹")
    parser.add_argument("--rate-hz", type=int, choices=(50, 100, 200), default=RATE_HZ,
                        help="50/100 Hz 使用生效目标，200 Hz 使用源位置和原始源速度")
    parser.add_argument("--history-ms", type=int, default=HISTORY_MS, help="首末帧时间跨度，ms")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="完整训练轮数")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="每批窗口数")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="AdamW 学习率")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="训练设备，默认使用可用的 CUDA 或 CPU")
    parser.add_argument("--max-steps", type=int, help="限制总优化步数，供真实数据短程试跑使用")
    parser.add_argument("--output", type=Path, help="按验证误差保存最佳检查点的位置")
    parser.add_argument("--master-archive", type=Path, help="已确认空载的主端性能日志")
    parser.add_argument("--archive-train-end-s", type=float, help="主端日志训练段结束时刻，单位 s，其后整段留出")
    args = parser.parse_args()
    if (args.master_archive is None) != (args.archive_train_end_s is None):
        parser.error("主端性能日志和训练截止时刻需同时指定")
    if args.master_archive is not None and (args.rate_hz != 200 or args.output is None):
        parser.error("含主端性能日志的实验需选择 200 Hz 并指定候选权重输出路径")
    period_ms = 1000 // args.rate_hz
    if args.history_ms < 2 * period_ms or args.history_ms % period_ms:
        parser.error(f"历史跨度需为 {period_ms} ms 的整数倍，且至少覆盖两个间隔")
    if min(args.epochs, args.batch_size, args.lr) <= 0 or (args.max_steps is not None and args.max_steps < 1):
        parser.error("轮数、批量、学习率及步数上限均须为正")
    if args.eval_runs is None:
        args.eval_runs = EVALUATION_RUNS if args.data_dir.resolve() == DATA_DIR.resolve() else ()
    return args


def load_split(root, validation_names, rate_hz, window_size, evaluation_names=()):
    directories = {p.parent.name: p.parent for p in sorted(root.glob("*/metadata.json"))}
    if not directories:
        raise ValueError(f"{root} 中没有包含 metadata.json 的轨迹轮次")
    held_out = set(validation_names)
    evaluation = set(evaluation_names)
    if evaluation & held_out or evaluation - directories.keys():
        raise ValueError("独立评分轮次必须存在且不能用于选权重")
    directories = {name: path for name, path in directories.items() if name not in evaluation}
    if not held_out < directories.keys():
        raise ValueError(f"验证轮次必须存在且至少留一轮训练。可选轮次为 {', '.join(directories)}")
    training, validation = [], []
    udp = rate_hz == 200 and any((d / "udp_feedback.csv").is_file() for d in directories.values())
    for name, directory in directories.items():
        segments = read_run(directory, rate_hz, window_size, udp)
        is_validation = name in held_out
        (validation if is_validation else training).extend(segments)
        print(f"{'验证' if is_validation else '训练'} {name}  "
              f"{sum(map(len, segments))} 帧，{len(segments)} 个连续片段")
    return training, validation, sorted(directories.keys() - held_out), udp


@torch.inference_mode()
def validate(model, loader, device):
    """按轴计算无负载电机力矩的 MAE，并与仅做重力预测的结果对照。"""
    model.eval()
    error_sum = torch.zeros(AXES, device=device)
    baseline_sum = torch.zeros_like(error_sum)
    for window in loader:
        window = window.to(device)
        measured = window[:, -1, -AXES:]
        error_sum += (model(window) - measured).abs().sum(dim=0)
        baseline_sum += measured.abs().sum(dim=0)
    return error_sum / len(loader.dataset), baseline_sum / len(loader.dataset)


def save_checkpoint(path, contents):
    with atomic_output(path, "xb") as stream:
        torch.save(contents, stream)


def format_axes(values):
    return "  ".join(f"{v:.3f}" for v in values.tolist())


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    window_size = 1 + args.history_ms // (1000 // args.rate_hz)
    training, validation, training_names, udp = load_split(args.data_dir, args.val_runs, args.rate_hz, window_size,
                                                           args.eval_runs)
    if args.master_archive is not None:
        if not udp:
            raise ValueError("主端性能日志需与采用原始源目标的 UDP 训练数据合用")
        extra, reserved = read_master_archive(args.master_archive, args.archive_train_end_s, window_size)
        for _, frames in extra:
            frames[:, -AXES:] -= gravity_torque(frames[:, :AXES])
            training.append(torch.from_numpy(frames).float())
        training_names.append(f"{args.master_archive.name} [0, {args.archive_train_end_s:g} s)")
        print(f"性能日志增加 {sum(len(f)-window_size+1 for _, f in extra)} 个训练窗，"
              f"另留出 {sum(len(f)-window_size+1 for _, f in reserved)} 个评估窗")
    batches = DataLoader(window_dataset(training, window_size), batch_size=args.batch_size, shuffle=True)
    held_out = DataLoader(window_dataset(validation, window_size), batch_size=args.batch_size)
    print(f"设备 {device}，{args.rate_hz} Hz，每窗 {window_size} 帧，"
          f"训练 {len(batches.dataset)} 窗，验证 {len(held_out.dataset)} 窗")

    model = FreeSpaceTorqueNet(HIDDEN_SIZE)
    model.fit_scaling(training)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    stem = "gravity_residual_smoke" if args.max_steps is not None else "gravity_residual"
    if args.rate_hz == 200:
        stem += "_udp" if udp else "_source"
    output = args.output or CHECKPOINT_DIR / f"{stem}_{args.rate_hz}hz.pt"
    best_score = float("inf")
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        count = 0
        for window in batches:
            window = window.to(device)
            target_residual = window[:, -1, -AXES:]
            normalized_error = (model(window) - target_residual) / model.scale[-AXES:]
            loss = F.smooth_l1_loss(normalized_error, torch.zeros_like(normalized_error))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            count += len(window)
            loss_sum += loss.detach() * len(window)
            step += 1
            if step == args.max_steps:
                break

        mae, baseline = validate(model, held_out, device)
        score = (mae / model.scale[-AXES:]).mean().item()
        print(f"第 {epoch} 轮，累计 {step} 步，本轮 {count} 窗，训练 SmoothL1 {loss_sum.item() / count:.5f}")
        print(f"验证 MAE（J1～J6，N·m）  {format_axes(mae)}")
        if epoch == 1:
            print(f"仅重力模型 MAE（J1～J6，N·m）  {format_axes(baseline)}")
        if score < best_score:
            best_score = score
            save_checkpoint(output, {
                "model": model.state_dict(), "hidden_size": HIDDEN_SIZE,
                "training_target": TRAINING_TARGET, "gravity_parameters": GRAVITY_PARAMETERS,
                "rate_hz": args.rate_hz, "window_size": window_size,
                "reference_fields": (("q_source", "qd_source") if udp else ("q_source", "qd_source_raw"))
                if args.rate_hz == 200 else ("q_ref", "qd_ref"),
                "training_runs": training_names, "validation_runs": sorted(args.val_runs),
                "evaluation_runs": sorted(args.eval_runs), "steps": step, "epoch": epoch, "validation_mae_nm": mae.tolist(),
            })
            print(f"已保存 {output}")
        if step == args.max_steps:
            break


if __name__ == "__main__":
    main()
