import argparse
import csv
import json
import os
import time

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
import torchvision.models as tv_models

from data.loaders import get_cifar_loaders
from models.vgg import (
    CIFARConvNet,
    CIFARDenseNet,
    CIFARGDPNet,
    CIFARInceptionLite,
    CIFARWideResNet,
    VGG_A_ResidualBNDropout,
    VGG_A_ResidualSE,
    get_number_of_parameters,
)
from utils.trainer import evaluate_loss_and_accuracy, set_random_seeds, train_one_model


def choose_device(device_str="auto"):
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str.startswith("cuda"):
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_cifar_loaders(args):
    loader_kwargs = {
        "root": args.data_root,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "train_items": args.train_items,
        "val_items": args.val_items,
        "test_items": args.test_items,
        "val_ratio": args.val_ratio,
        "split_seed": args.split_seed,
    }
    try:
        return get_cifar_loaders(**loader_kwargs, augment_train=not args.no_augment)
    except TypeError as exc:
        if "augment_train" not in str(exc):
            raise
        print("Current data loader does not support augment_train; continuing without train augmentation.")
        return get_cifar_loaders(**loader_kwargs)


def plot_training_curves(history, save_path):
    epochs = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["epoch_train_loss"], label="train_loss", color="#1f77b4")
    axes[0].plot(epochs, history["epoch_val_loss"], label="val_loss", color="#d62728")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["epoch_train_acc"], label="train_acc", color="#1f77b4")
    axes[1].plot(epochs, history["epoch_val_acc"], label="val_acc", color="#d62728")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def build_scheduler(optimizer, args):
    if args.lr_scheduler == "none":
        return None
    if args.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    if args.lr_scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    raise ValueError(f"Unsupported lr_scheduler: {args.lr_scheduler}")


def build_model(model_name, args):
    kwargs = {
        "base_channels": args.base_channels,
        "activation": args.activation,
        "dropout": args.dropout,
    }
    if model_name == "cifar_convnet":
        return CIFARConvNet(**kwargs)
    if model_name == "inception_lite":
        return CIFARInceptionLite(**kwargs, se_reduction=args.se_reduction)
    if model_name == "residual":
        return VGG_A_ResidualBNDropout(**kwargs)
    if model_name == "residual_se":
        return VGG_A_ResidualSE(**kwargs, se_reduction=args.se_reduction)
    if model_name == "cifar_resnet18":
        model = tv_models.resnet18(weights=None, num_classes=10)
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model
    if model_name in ["cifar_googlenet", "googlenet"]:
        model = tv_models.googlenet(weights=None, aux_logits=False, num_classes=10)
        model.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        model.maxpool1 = nn.Identity()
        model.maxpool2 = nn.Identity()
        return model
    # -------- CIFAR-adapted high-accuracy architectures --------
    if model_name in ["wrn", "wide_resnet"]:
        return CIFARWideResNet(
            **kwargs,
            depth=args.wrn_depth,
            widen_factor=args.wrn_widen_factor,
            se_reduction=args.se_reduction,
        )
    if model_name in ["densenet", "densenet_bc"]:
        return CIFARDenseNet(
            **kwargs,
            depth=args.densenet_depth,
            growth_rate=args.densenet_growth_rate,
            compression=args.densenet_compression,
            se_reduction=args.se_reduction,
        )
    if model_name == "gdpnet":
        return CIFARGDPNet(**kwargs)
    raise ValueError(f"Unsupported model: {model_name}")


def unwrap_logits(output):
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "logits"):
        return output.logits
    return output


def evaluate_topk_accuracy(model, data_loader, device, topk=(1, 5)):
    model.eval()
    max_k = max(topk)
    correct = {k: 0 for k in topk}
    total = 0

    with torch.no_grad():
        for x, y in data_loader:
            x = x.to(device)
            y = y.to(device)
            logits = unwrap_logits(model(x))
            _, pred = logits.topk(max_k, dim=1)
            pred = pred.t()
            matches = pred.eq(y.view(1, -1).expand_as(pred))
            for k in topk:
                correct[k] += matches[:k].reshape(-1).float().sum().item()
            total += y.size(0)

    return {k: correct[k] / max(total, 1) for k in topk}


def write_results(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def run_one_model(model_name, args, device, train_loader, val_loader, test_loader, run_dir):
    model = build_model(model_name, args)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = build_scheduler(optimizer, args)

    log_csv_path = os.path.join(run_dir, "train_log.csv")
    best_model_path = os.path.join(run_dir, "best_model.pt")
    curve_path = os.path.join(run_dir, "training_curves.png")

    start_time = time.perf_counter()
    history = train_one_model(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs_n=args.epochs,
        scheduler=scheduler,
        log_csv_path=log_csv_path,
        best_model_path=best_model_path,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        grad_clip_norm=args.grad_clip_norm,
    )
    train_time_sec = time.perf_counter() - start_time
    plot_training_curves(history, curve_path)

    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    val_loss, val_acc = evaluate_loss_and_accuracy(model, val_loader, criterion, device)
    test_loss, test_acc = evaluate_loss_and_accuracy(model, test_loader, criterion, device)
    test_topk = evaluate_topk_accuracy(model, test_loader, device, topk=(1, 5))
    result = {
        "model_name": model_name,
        "params": int(get_number_of_parameters(model)),
        "best_val_acc": float(max(history["epoch_val_acc"])),
        "final_val_acc": float(val_acc),
        "final_val_loss": float(val_loss),
        "test_acc": float(test_acc),
        "test_top1_acc": float(test_topk[1]),
        "test_top5_acc": float(test_topk[5]),
        "test_loss": float(test_loss),
        "epochs_ran": int(len(history["epoch"])),
        "train_time_sec": float(train_time_sec),
        "train_time_min": float(train_time_sec / 60.0),
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "base_channels": args.base_channels,
        "activation": args.activation,
        "dropout": args.dropout,
        "run_dir": run_dir,
    }

    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def parse_args():
    p = argparse.ArgumentParser(description="Compare CIFAR-10 model architectures")
    p.add_argument("--models", default="cifar_convnet,inception_lite,residual,residual_se,cifar_resnet18,cifar_googlenet,wrn,gdpnet")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-csv", default="./outputs/model_comparison.csv")
    p.add_argument("--runs-dir", default="./outputs/model_comparison_runs")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--train-items", type=int, default=-1)
    p.add_argument("--val-items", type=int, default=-1)
    p.add_argument("--test-items", type=int, default=-1)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--activation", choices=["relu", "gelu", "leaky_relu"], default="relu")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--se-reduction", type=int, default=16)
    p.add_argument("--lr-scheduler", choices=["cosine", "step", "none"], default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=15)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--early-stop-min-delta", type=float, default=0.0)
    p.add_argument("--grad-clip-norm", type=float, default=5.0)
    p.add_argument("--no-augment", action="store_true")

    # ---- CIFAR-adapted model hyper-parameters ----
    p.add_argument("--wrn-depth", type=int, default=28,
                   help="WRN depth (must satisfy (depth-4)%%6==0, e.g. 28, 34, 40)")
    p.add_argument("--wrn-widen-factor", type=int, default=5,
                   help="WRN width multiplier k (5→ ~9M, 10→ ~36M params)")
    p.add_argument("--densenet-depth", type=int, default=100,
                   help="DenseNet total layers (100 → 16 bottleneck layers per block)")
    p.add_argument("--densenet-growth-rate", type=int, default=20,
                   help="DenseNet growth rate k (CIFAR-adapted default: 20)")
    p.add_argument("--densenet-compression", type=float, default=0.5,
                   help="DenseNet transition compression factor θ")

    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.runs_dir, exist_ok=True)

    device = choose_device(args.device)
    set_random_seeds(seed_value=args.seed, device="cuda" if device.type == "cuda" else "cpu")
    train_loader, val_loader, test_loader = build_cifar_loaders(args)
    print(f"Using device: {device}")
    print(f"Split sizes: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    model_names = [x.strip() for x in args.models.split(",") if x.strip()]
    results = []
    for i, model_name in enumerate(model_names, start=1):
        run_dir = os.path.join(args.runs_dir, f"model_{i:02d}_{model_name}")
        os.makedirs(run_dir, exist_ok=True)
        config = vars(args).copy()
        config["model_name"] = model_name
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2)

        print(f"[{i}/{len(model_names)}] Training {model_name}")
        result = run_one_model(model_name, args, device, train_loader, val_loader, test_loader, run_dir)
        print(
            f"  val_acc={result['final_val_acc']:.4f}, "
            f"test_top1={result['test_top1_acc']:.4f}, "
            f"test_top5={result['test_top5_acc']:.4f}, "
            f"time_min={result['train_time_min']:.2f}, "
            f"params={result['params']}"
        )
        results.append(result)

    results = sorted(results, key=lambda x: x["test_top1_acc"], reverse=True)
    write_results(args.output_csv, results)
    print(f"Saved comparison csv to {args.output_csv}")
    print(f"Saved per-model files under {args.runs_dir}")


if __name__ == "__main__":
    main()
