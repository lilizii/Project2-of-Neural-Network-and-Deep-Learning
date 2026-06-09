import argparse
import csv
import json
import os

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn

from data.loaders import get_cifar_loaders
from models.vgg import CIFARConvNet, VGG_A_ResidualBNDropout, get_number_of_parameters
from utils.losses import FocalLoss
from utils.trainer import set_random_seeds, train_one_model


def choose_device(device_str="auto"):
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str.startswith("cuda"):
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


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


def build_loss(loss_name):
    if loss_name == "ce":
        return nn.CrossEntropyLoss()
    if loss_name == "ce_ls":
        return nn.CrossEntropyLoss(label_smoothing=0.1)
    if loss_name == "focal":
        return FocalLoss(gamma=2.0)
    raise ValueError(f"Unsupported loss: {loss_name}")


def build_optimizer(opt_name, model, lr, weight_decay):
    if opt_name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if opt_name == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.99, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {opt_name}")


def build_scheduler(optimizer, args):
    if args.lr_scheduler == "none":
        return None
    if args.lr_scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    if args.lr_scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size, gamma=args.gamma)
    if args.lr_scheduler == "multistep":
        milestones = [int(x) for x in args.milestones.split(",") if x.strip()]
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=args.gamma)
    raise ValueError(f"Unsupported lr_scheduler: {args.lr_scheduler}")


def build_exp_name(index, cfg):
    return (
        f"exp_{index:03d}_"
        f"{cfg['model_name']}_"
        f"c{cfg['base_channels']}_"
        f"{cfg['activation']}_"
        f"{cfg['loss_name']}_"
        f"wd{cfg['weight_decay']}_"
        f"l1{cfg['l1_lambda']}_"
        f"{cfg['optimizer']}_lr{cfg['lr']}"
    )


def run_one_experiment(cfg, args, device, train_loader, val_loader, exp_dir):
    model_cls = CIFARConvNet if cfg["model_name"] == "improved" else VGG_A_ResidualBNDropout
    model = model_cls(
        base_channels=cfg["base_channels"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
    )
    criterion = build_loss(cfg["loss_name"])
    optimizer = build_optimizer(cfg["optimizer"], model, cfg["lr"], cfg["weight_decay"])
    scheduler = build_scheduler(optimizer, args)

    log_csv_path = os.path.join(exp_dir, "train_log.csv")
    best_model_path = os.path.join(exp_dir, "best_model.pt")
    curve_path = os.path.join(exp_dir, "training_curves.png")

    history = train_one_model(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs_n=args.epochs,
        scheduler=scheduler,
        l1_lambda=cfg["l1_lambda"],
        log_csv_path=log_csv_path,
        best_model_path=best_model_path,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        grad_clip_norm=args.grad_clip_norm,
    )

    plot_training_curves(history, curve_path)

    result = {
        **cfg,
        "params": int(get_number_of_parameters(model)),
        "best_val_acc": float(max(history["epoch_val_acc"])),
        "last_val_acc": float(history["epoch_val_acc"][-1]),
        "last_train_loss": float(history["epoch_train_loss"][-1]),
        "exp_dir": exp_dir,
    }

    with open(os.path.join(exp_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def write_results(path, rows):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def build_experiment_grid():
    base = {
        "model_name": "improved",
        "base_channels": 64,
        "activation": "relu",
        "dropout": 0.2,
        "loss_name": "ce",
        "weight_decay": 5e-4,
        "l1_lambda": 0.0,
        "optimizer": "adamw",
        "lr": 1e-2,
    }

    exps = [base]
    for c in [32, 64]:
        exps.append({**base, "base_channels": c})
    exps.append({**base, "base_channels": 96, "lr": 1e-3})

    exps.extend([
        {**base, "loss_name": "ce", "weight_decay": 0.0, "l1_lambda": 0.0},
        {**base, "loss_name": "ce", "weight_decay": 0.0, "l1_lambda": 1e-6},
        {**base, "loss_name": "ce_ls", "weight_decay": 5e-4},
        {**base, "loss_name": "focal", "weight_decay": 5e-4},
    ])

    for act in ["relu", "gelu"]:
        exps.append({**base, "activation": act})
    exps.append({**base, "activation": "leaky_relu", "lr": 1e-3})

    exps.extend([
        {**base, "optimizer": "sgd", "lr": 0.05},
        {**base, "optimizer": "adam", "lr": 1e-3},
        {**base, "optimizer": "adamw", "lr": 1e-3},
        {**base, "optimizer": "rmsprop", "lr": 1e-3},
    ])

    uniq = []
    seen = set()
    for e in exps:
        k = tuple(sorted(e.items()))
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    return uniq


def filter_experiment_grid(grid, only):
    if only == "all":
        return grid

    selected = {x.strip() for x in only.split(",") if x.strip()}
    filtered = []
    for cfg in grid:
        keep = False
        if "c96" in selected and cfg["base_channels"] == 96:
            keep = True
        if "leaky_relu" in selected and cfg["activation"] == "leaky_relu":
            keep = True
        if "improved" in selected and cfg["model_name"] == "improved":
            keep = True
        if "residual" in selected and cfg["model_name"] == "residual":
            keep = True
        if keep:
            filtered.append(cfg)
    return filtered


def parse_args():
    p = argparse.ArgumentParser(description="Task-1 exploration runner")
    p.add_argument("--data-root", default="./data")
    p.add_argument("--output-csv", default="./outputs/task1_experiments.csv")
    p.add_argument("--runs-dir", default="./outputs/task1_runs")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--train-items", type=int, default=-1)
    p.add_argument("--val-items", type=int, default=-1)
    p.add_argument("--test-items", type=int, default=-1)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="auto")
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--early-stop-min-delta", type=float, default=0.0)
    p.add_argument("--lr-scheduler", choices=["cosine", "step", "multistep", "none"], default="cosine")
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--step-size", type=int, default=10)
    p.add_argument("--gamma", type=float, default=0.1)
    p.add_argument("--milestones", default="10,15")
    p.add_argument("--grad-clip-norm", type=float, default=5.0)
    p.add_argument("--only", default="all", help="Use c96, leaky_relu, or comma-separated values such as c96,leaky_relu.")
    p.add_argument("--no-augment", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.runs_dir, exist_ok=True)

    device = choose_device(args.device)
    set_random_seeds(seed_value=args.seed, device="cuda" if device.type == "cuda" else "cpu")

    train_loader, val_loader, test_loader = get_cifar_loaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_items=args.train_items,
        val_items=args.val_items,
        test_items=args.test_items,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        augment_train=not args.no_augment,
    )
    print(f"Split sizes: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    grid = filter_experiment_grid(build_experiment_grid(), args.only)
    if not grid:
        raise ValueError(f"No experiments selected by --only={args.only}")
    results = []
    for i, cfg in enumerate(grid, start=1):
        exp_name = build_exp_name(i, cfg)
        exp_dir = os.path.join(args.runs_dir, exp_name)
        os.makedirs(exp_dir, exist_ok=True)

        with open(os.path.join(exp_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

        print(f"[{i}/{len(grid)}] {cfg}")
        row = run_one_experiment(cfg, args, device, train_loader, val_loader, exp_dir)
        print(f"  best_val_acc={row['best_val_acc']:.4f}, params={row['params']}")
        results.append(row)

    results = sorted(results, key=lambda x: x["best_val_acc"], reverse=True)
    write_results(args.output_csv, results)
    print(f"Saved summary csv to {args.output_csv}")
    print(f"Saved per-experiment files under {args.runs_dir}")


if __name__ == "__main__":
    main()
