import argparse
import csv
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from data.loaders import get_cifar_loaders
from models.vgg import VGG_A, VGG_BatchNorm, get_number_of_parameters
from utils.trainer import evaluate_loss_and_accuracy, set_random_seeds


def choose_device(device_str="auto"):
    if device_str == "cpu":
        return torch.device("cpu")
    if device_str.startswith("cuda"):
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_loaders(args):
    return get_cifar_loaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_items=args.train_items,
        val_items=args.val_items,
        test_items=args.test_items,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
        augment_train=False,
    )


def compute_envelope(loss_sequences):
    """Compute min/max envelope across sequences, skipping NaN-infected ones."""
    clean = [np.array(s, dtype=np.float64) for s in loss_sequences
             if not np.any(np.isnan(s)) and not np.any(np.isinf(s))]
    if len(clean) == 0:
        clean = [np.array(s, dtype=np.float64) for s in loss_sequences]
    max_len = max(len(seq) for seq in clean)
    padded = np.full((len(clean), max_len), np.nan, dtype=np.float64)
    for i, seq in enumerate(clean):
        padded[i, :len(seq)] = seq
    return np.nanmin(padded, axis=0), np.nanmax(padded, axis=0)


def flatten_params(model):
    return torch.cat([p.detach().view(-1) for p in model.parameters() if p.requires_grad])


def flatten_grads(model):
    grads = []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            grads.append(torch.zeros_like(p).view(-1))
        else:
            grads.append(p.grad.detach().view(-1))
    return torch.cat(grads)


def plot_training_curves(histories, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = {"VGG-A": "#d62728", "VGG-A-BN": "#1f77b4"}

    for name, history in histories.items():
        epochs = history["epoch"]
        axes[0].plot(epochs, history["epoch_train_loss"], color=colors[name], linestyle="-", label=f"{name} train")
        axes[0].plot(epochs, history["epoch_val_loss"], color=colors[name], linestyle="--", label=f"{name} val")
        axes[1].plot(epochs, history["epoch_train_acc"], color=colors[name], linestyle="-", label=f"{name} train")
        axes[1].plot(epochs, history["epoch_val_acc"], color=colors[name], linestyle="--", label=f"{name} val")

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].legend()
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_loss_landscape(min_no_bn, max_no_bn, min_bn, max_bn, save_path,
                        log_scale=True, skip_steps=20):
    """Plot loss landscape envelope, skipping NaN steps and using log scale.

    log_scale=True makes the envelope visible even when initial loss spikes
    (from high-LR models) dominate the linear-scale y-axis.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def _trim(arr):
        finite = np.isfinite(arr)
        if not np.any(finite):
            return arr, np.arange(len(arr))
        first = int(np.argmax(finite))
        last = len(arr) - int(np.argmax(finite[::-1]))
        return arr[first:last], np.arange(first, last)

    for ax, use_log, title_suffix in [
        (axes[0], False, "linear scale"),
        (axes[1], True, "log scale"),
    ]:
        for (min_arr, max_arr, color, label) in [
            (min_no_bn, max_no_bn, "#d62728", "VGG-A"),
            (min_bn, max_bn, "#1f77b4", "VGG-A-BN"),
        ]:
            min_v, steps = _trim(min_arr[skip_steps:])
            max_v, _ = _trim(max_arr[skip_steps:])
            steps = steps + skip_steps

            ax.plot(steps, min_v, color=color, linewidth=1.2, label=f"{label}  min")
            ax.plot(steps, max_v, color=color, linewidth=1.2, linestyle="--", label=f"{label}  max")
            ax.fill_between(steps, min_v, max_v, color=color, alpha=0.15)

        if use_log:
            ax.set_yscale("log")

        ax.set_xlabel("Training step")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title(f"Loss landscape envelope  ({title_suffix})")
        ax.legend(fontsize=8)

    fig.suptitle("VGG-A vs VGG-A-BN — loss landscape across learning rates",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150)
    plt.close()


def _moving_average(arr, window=20):
    """Simple moving average for smoothing noisy per-step signals."""
    if window <= 1 or len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def plot_metric_comparison(histories, metric_key, ylabel, title, save_path, smooth_window=0):
    """Plot a single per-step metric for VGG-A vs VGG-A-BN  (one LR each).

    Parameters
    ----------
    smooth_window : int
        Moving-average window size.  0 = no smoothing.
        20–50 is reasonable for per-step gradient metrics (~4k steps).
    """
    plt.figure(figsize=(10, 5))
    colors = {"VGG-A": "#d62728", "VGG-A-BN": "#1f77b4"}
    for name, history in histories.items():
        values = np.array(history[metric_key], dtype=np.float64)
        # Strip NaN  (step 0 may be NaN for gradient metrics)
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        first = int(np.argmax(finite))
        values = values[first:]
        if smooth_window > 0:
            values = _moving_average(values, smooth_window)
        steps = np.arange(len(values))
        plt.plot(steps, values, color=colors[name], linewidth=1.2, label=name)
    plt.xlabel("Training step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_per_lr_validation_curves(lrs, no_bn_histories, bn_histories, save_path):
    """Validation accuracy & loss for every LR — VGG-A vs VGG-A-BN.

    Shows that BN improves validation performance consistently across
    a range of learning rates, not just at a single well-tuned value.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    reds = plt.cm.Reds(np.linspace(0.45, 0.95, len(lrs)))
    blues = plt.cm.Blues(np.linspace(0.45, 0.95, len(lrs)))

    for i, lr in enumerate(lrs):
        epochs_nb = no_bn_histories[lr]["epoch"]
        epochs_bn = bn_histories[lr]["epoch"]
        axes[0].plot(epochs_nb, no_bn_histories[lr]["epoch_val_acc"],
                     color=reds[i], linewidth=1.2, marker="o", markersize=3,
                     label=f"VGG-A  lr={lr:g}")
        axes[0].plot(epochs_bn, bn_histories[lr]["epoch_val_acc"],
                     color=blues[i], linewidth=1.2, marker="s", markersize=3,
                     label=f"VGG-A-BN  lr={lr:g}")
        axes[1].plot(epochs_nb, no_bn_histories[lr]["epoch_val_loss"],
                     color=reds[i], linewidth=1.2, marker="o", markersize=3,
                     label=f"VGG-A  lr={lr:g}")
        axes[1].plot(epochs_bn, bn_histories[lr]["epoch_val_loss"],
                     color=blues[i], linewidth=1.2, marker="s", markersize=3,
                     label=f"VGG-A-BN  lr={lr:g}")

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation accuracy")
    axes[0].set_title("Validation accuracy  (all LRs)")
    axes[0].legend(fontsize=6, ncol=2, loc="lower right")

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation loss")
    axes[1].set_title("Validation loss  (all LRs)")
    axes[1].legend(fontsize=6, ncol=2, loc="upper right")

    fig.suptitle("VGG-A vs VGG-A-BN across learning rates — BN helps at every LR",
                 fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_lr_test_bars(lrs, no_bn_histories, bn_histories, no_bn_models, bn_models,
                      test_loader, criterion, device, save_path):
    """Grouped bar chart: test accuracy vs learning rate.

    Quantifies the robustness benefit of BN — VGG-A-BN maintains higher
    test accuracy across diverse learning rates.
    """
    no_bn_tests = []
    bn_tests = []
    no_bn_best_vals = []
    bn_best_vals = []

    for lr in lrs:
        _, test_acc_nb = evaluate_loss_and_accuracy(no_bn_models[lr], test_loader, criterion, device)
        _, test_acc_bn = evaluate_loss_and_accuracy(bn_models[lr], test_loader, criterion, device)
        no_bn_tests.append(test_acc_nb)
        bn_tests.append(test_acc_bn)
        no_bn_best_vals.append(max(no_bn_histories[lr]["epoch_val_acc"]))
        bn_best_vals.append(max(bn_histories[lr]["epoch_val_acc"]))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(lrs))
    width = 0.35

    # Panel 1: test accuracy
    bars1 = axes[0].bar(x - width / 2, no_bn_tests, width, color="#d62728", alpha=0.85, label="VGG-A")
    bars2 = axes[0].bar(x + width / 2, bn_tests, width, color="#1f77b4", alpha=0.85, label="VGG-A-BN")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{lr:g}" for lr in lrs])
    axes[0].set_xlabel("Learning rate")
    axes[0].set_ylabel("Test accuracy")
    axes[0].set_title("Test accuracy by learning rate")
    axes[0].legend()
    for bar, val in zip(bars1, no_bn_tests):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                     f"{val:.4f}", ha="center", fontsize=7, fontweight="bold")
    for bar, val in zip(bars2, bn_tests):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                     f"{val:.4f}", ha="center", fontsize=7, fontweight="bold")

    # Panel 2: best validation accuracy  (for reference)
    axes[1].bar(x - width / 2, no_bn_best_vals, width, color="#d62728", alpha=0.85, label="VGG-A")
    axes[1].bar(x + width / 2, bn_best_vals, width, color="#1f77b4", alpha=0.85, label="VGG-A-BN")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"{lr:g}" for lr in lrs])
    axes[1].set_xlabel("Learning rate")
    axes[1].set_ylabel("Best validation accuracy")
    axes[1].set_title("Best val accuracy by learning rate")
    axes[1].legend()
    for bar, val in zip(axes[1].containers[0], no_bn_best_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                     f"{val:.4f}", ha="center", fontsize=7, fontweight="bold")
    for bar, val in zip(axes[1].containers[1], bn_best_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                     f"{val:.4f}", ha="center", fontsize=7, fontweight="bold")

    fig.suptitle("BN makes VGG-A robust to learning rate choice", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_metric_envelope(min_no_bn, max_no_bn, min_bn, max_bn, ylabel, title, save_path):
    """Plot min/max envelope across learning rates for a single metric.

    Shows VGG-A and VGG-A-BN on the same figure with fill_between,
    making it easy to compare landscape smoothness between the two.
    """
    plt.figure(figsize=(10, 5))

    def _trim_nan(arr):
        """Strip leading NaN entries (step 0 has no previous gradient)."""
        finite = np.isfinite(arr)
        if not np.any(finite):
            return arr, np.arange(len(arr))
        first = int(np.argmax(finite))
        return arr[first:], np.arange(first, len(arr))

    min_nobn_clean, steps_nobn = _trim_nan(min_no_bn)
    max_nobn_clean, _ = _trim_nan(max_no_bn)
    min_bn_clean, steps_bn = _trim_nan(min_bn)
    max_bn_clean, _ = _trim_nan(max_bn)

    plt.plot(steps_nobn, min_nobn_clean, color="#d62728", linewidth=1.2, label="VGG-A  min")
    plt.plot(steps_nobn, max_nobn_clean, color="#d62728", linewidth=1.2, linestyle="--", label="VGG-A  max")
    plt.fill_between(steps_nobn, min_nobn_clean, max_nobn_clean, color="#d62728", alpha=0.18)

    plt.plot(steps_bn, min_bn_clean, color="#1f77b4", linewidth=1.2, label="VGG-A-BN  min")
    plt.plot(steps_bn, max_bn_clean, color="#1f77b4", linewidth=1.2, linestyle="--", label="VGG-A-BN  max")
    plt.fill_between(steps_bn, min_bn_clean, max_bn_clean, color="#1f77b4", alpha=0.18)

    plt.xlabel("Training step")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_combined_dashboard(
    loss_min_no_bn, loss_max_no_bn, loss_min_bn, loss_max_bn,
    gp_hist_no_bn, gp_hist_bn,
    smooth_hist_no_bn, smooth_hist_bn,
    save_path,
    smooth_window=30,
):
    """3-panel dashboard: loss envelope + single-LR gradient predictiveness & β-smoothness.

    Panel 1 – Loss landscape envelope across LRs (smooth enough to show min/max)
    Panel 2 – Gradient predictiveness for main LR (smoothed moving average)
    Panel 3 – β-smoothness for main LR (smoothed moving average)

    Reference: Santurkar et al. (NeurIPS 2018) "How Does Batch Normalization
    Help Optimization?"
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    def _trim_nan(arr):
        finite = np.isfinite(arr)
        if not np.any(finite):
            return arr, np.arange(len(arr))
        first = int(np.argmax(finite))
        return arr[first:], np.arange(first, len(arr))

    # ---- Panel 1: Loss landscape (full envelope, all LRs) ----
    ax = axes[0]
    min_nb, steps_nb = _trim_nan(loss_min_no_bn)
    max_nb, _ = _trim_nan(loss_max_no_bn)
    min_bn, steps_bn = _trim_nan(loss_min_bn)
    max_bn, _ = _trim_nan(loss_max_bn)
    ax.plot(steps_nb, min_nb, color="#d62728", linewidth=1.0, label="VGG-A min")
    ax.plot(steps_nb, max_nb, color="#d62728", linewidth=1.0, linestyle="--", label="VGG-A max")
    ax.fill_between(steps_nb, min_nb, max_nb, color="#d62728", alpha=0.18)
    ax.plot(steps_bn, min_bn, color="#1f77b4", linewidth=1.0, label="VGG-A-BN min")
    ax.plot(steps_bn, max_bn, color="#1f77b4", linewidth=1.0, linestyle="--", label="VGG-A-BN max")
    ax.fill_between(steps_bn, min_bn, max_bn, color="#1f77b4", alpha=0.18)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("(a) Loss landscape  (all LRs)")

    # ---- Panel 2: Gradient predictiveness  (single LR, smoothed) ----
    ax = axes[1]
    for hist, color, label in [
        (gp_hist_no_bn, "#d62728", "VGG-A"),
        (gp_hist_bn, "#1f77b4", "VGG-A-BN"),
    ]:
        vals = np.array(hist, dtype=np.float64)
        finite = np.isfinite(vals)
        if np.any(finite):
            vals = vals[int(np.argmax(finite)):]
            if smooth_window > 0 and len(vals) > smooth_window:
                vals = _moving_average(vals, smooth_window)
            ax.plot(np.arange(len(vals)), vals, color=color, linewidth=1.0, label=label)
    ax.set_xlabel("Training step  (smoothed)")
    ax.set_ylabel("Cosine similarity")
    ax.set_title("(b) Gradient predictiveness")

    # ---- Panel 3: β-smoothness  (single LR, smoothed) ----
    ax = axes[2]
    for hist, color, label in [
        (smooth_hist_no_bn, "#d62728", "VGG-A"),
        (smooth_hist_bn, "#1f77b4", "VGG-A-BN"),
    ]:
        vals = np.array(hist, dtype=np.float64)
        finite = np.isfinite(vals)
        if np.any(finite):
            vals = vals[int(np.argmax(finite)):]
            if smooth_window > 0 and len(vals) > smooth_window:
                vals = _moving_average(vals, smooth_window)
            ax.plot(np.arange(len(vals)), vals, color=color, linewidth=1.0, label=label)
    ax.set_xlabel("Training step  (smoothed)")
    ax.set_ylabel(r"max ‖∇L diff‖ / ‖θ diff‖")
    ax.set_title("(c) β-smoothness")

    for ax in axes:
        ax.legend(fontsize=7)

    fig.suptitle(
        "BN effect on optimization landscape  (Santurkar et al. 2018):\n"
        "tighter loss envelope, higher gradient predictiveness, lower β-smoothness",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=150)
    plt.close()


def compute_metric_stats(sequences):
    """Compute summary statistics from per-LR metric sequences (strips NaN)."""
    vals = np.concatenate([s[1:] if len(s) > 1 else s for s in sequences])
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan")}
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
    }


def write_summary_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_single_model(model_name, model_cls, lr, args, device, train_loader, val_loader, run_dir):
    set_random_seeds(seed_value=args.seed, device="cuda" if device.type == "cuda" else "cpu")
    safe_name = model_name.replace("/", "_")
    model = model_cls().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = {
        "epoch": [],
        "epoch_train_loss": [],
        "epoch_train_acc": [],
        "epoch_val_loss": [],
        "epoch_val_acc": [],
        "step_losses": [],
        "grad_change_norm": [],
        "grad_predictiveness": [],
        "max_grad_diff_over_distance": [],
    }
    log_path = os.path.join(run_dir, f"{safe_name}_lr{lr:g}_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])

    prev_grad = None
    prev_params = None
    running_max_grad_diff = 0.0
    eps = 1e-12

    for epoch_idx in range(args.epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            params_before = flatten_params(model)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)

            # Early-exit on divergence  (typical for VGG-A w/o BN at high LR)
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  WARNING: {model_name} lr={lr:g} diverged at "
                      f"epoch {epoch_idx + 1} — stopping training early")
                history["diverged"] = True
                break

            loss.backward()
            grad = flatten_grads(model)

            if prev_grad is None:
                grad_change = np.nan
                grad_predictiveness = np.nan
                max_grad_diff = np.nan
            else:
                grad_delta = torch.norm(grad - prev_grad).item()
                param_delta = torch.norm(params_before - prev_params).item()
                grad_change = grad_delta
                grad_predictiveness = torch.nn.functional.cosine_similarity(
                    grad, prev_grad, dim=0, eps=eps
                ).item()
                running_max_grad_diff = max(running_max_grad_diff, grad_delta / (param_delta + eps))
                max_grad_diff = running_max_grad_diff

            optimizer.step()

            prev_grad = grad.detach().clone()
            prev_params = params_before.detach().clone()
            history["step_losses"].append(float(loss.item()))
            history["grad_change_norm"].append(float(grad_change))
            history["grad_predictiveness"].append(float(grad_predictiveness))
            history["max_grad_diff_over_distance"].append(float(max_grad_diff))

            running_loss += float(loss.item())
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        if history.get("diverged"):
            break

        train_loss = running_loss / max(len(train_loader), 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = evaluate_loss_and_accuracy(model, val_loader, criterion, device)
        history["epoch"].append(epoch_idx + 1)
        history["epoch_train_loss"].append(train_loss)
        history["epoch_train_acc"].append(train_acc)
        history["epoch_val_loss"].append(val_loss)
        history["epoch_val_acc"].append(val_acc)

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch_idx + 1, train_loss, val_loss, train_acc, val_acc])

        print(
            f"{model_name} lr={lr:g} epoch={epoch_idx + 1}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

    torch.save(model.state_dict(), os.path.join(run_dir, f"{safe_name}_lr{lr:g}_final.pt"))
    for key in [
        "step_losses",
        "grad_change_norm",
        "grad_predictiveness",
        "max_grad_diff_over_distance",
    ]:
        np.save(os.path.join(run_dir, f"{safe_name}_lr{lr:g}_{key}.npy"), np.array(history[key]))
    return model, history


def run_model_family(label, model_cls, lrs, args, device, train_loader, val_loader, run_dir):
    all_step_losses = []
    all_grad_changes = []
    all_grad_predictiveness = []
    all_max_grad_diff = []
    lr_histories = {}
    lr_models = {}
    for lr in lrs:
        model, history = train_single_model(label, model_cls, lr, args, device, train_loader, val_loader, run_dir)
        all_step_losses.append(history["step_losses"])
        all_grad_changes.append(history["grad_change_norm"])
        all_grad_predictiveness.append(history["grad_predictiveness"])
        all_max_grad_diff.append(history["max_grad_diff_over_distance"])
        lr_histories[lr] = history
        lr_models[lr] = model

    min_curve, max_curve = compute_envelope(all_step_losses)
    np.save(os.path.join(run_dir, f"{label}_min_curve.npy"), min_curve)
    np.save(os.path.join(run_dir, f"{label}_max_curve.npy"), max_curve)

    envelopes = {}
    for metric_name, sequences in [
        ("grad_change_norm", all_grad_changes),
        ("grad_predictiveness", all_grad_predictiveness),
        ("max_grad_diff_over_distance", all_max_grad_diff),
    ]:
        min_metric, max_metric = compute_envelope(sequences)
        np.save(os.path.join(run_dir, f"{label}_{metric_name}_min_curve.npy"), min_metric)
        np.save(os.path.join(run_dir, f"{label}_{metric_name}_max_curve.npy"), max_metric)
        envelopes[metric_name] = (min_metric, max_metric)

    # Per-LR sequences for overlay plots  (keyed by metric name)
    per_lr_sequences = {
        "step_losses": all_step_losses,
        "grad_change_norm": all_grad_changes,
        "grad_predictiveness": all_grad_predictiveness,
        "max_grad_diff_over_distance": all_max_grad_diff,
    }
    return min_curve, max_curve, lr_histories, envelopes, per_lr_sequences, lr_models


def parse_args():
    parser = argparse.ArgumentParser(description="Task 2: VGG-A with/without BN and loss landscape")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output-dir", default="./outputs/task2_bn")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--train-items", type=int, default=-1)
    parser.add_argument("--val-items", type=int, default=-1)
    parser.add_argument("--test-items", type=int, default=-1)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--landscape-lrs", default="0.001,0.002,0.0001,0.0005")
    parser.add_argument("--main-lr", type=float, default=0.001)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = choose_device(args.device)
    set_random_seeds(seed_value=args.seed, device="cuda" if device.type == "cuda" else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = build_loaders(args)
    print(f"Split sizes: train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, test={len(test_loader.dataset)}")

    lrs = [float(x) for x in args.landscape_lrs.split(",") if x.strip()]
    print(f"Learning rates for loss landscape: {lrs}")

    min_no_bn, max_no_bn, no_bn_histories, no_bn_env, no_bn_seqs, no_bn_models = run_model_family(
        "VGG-A", VGG_A, lrs, args, device, train_loader, val_loader, args.output_dir
    )
    min_bn, max_bn, bn_histories, bn_env, bn_seqs, bn_models = run_model_family(
        "VGG-A-BN", VGG_BatchNorm, lrs, args, device, train_loader, val_loader, args.output_dir
    )

    out = args.output_dir

    # ---- 2.3.1  Loss landscape (Lipschitzness) ----
    plot_loss_landscape(
        min_no_bn, max_no_bn, min_bn, max_bn,
        os.path.join(out, "loss_landscape_bn_vs_no_bn.png"),
    )

    # ---- 2.3.2  Gradient predictiveness  (single LR, smoothed) ----
    main_histories = {
        "VGG-A": no_bn_histories.get(args.main_lr, next(iter(no_bn_histories.values()))),
        "VGG-A-BN": bn_histories.get(args.main_lr, next(iter(bn_histories.values()))),
    }
    plot_metric_comparison(
        main_histories, "grad_predictiveness",
        ylabel="Cosine similarity  ∇Lₜ₋₁ · ∇Lₜ  (smoothed)",
        title=f"Gradient predictiveness  (lr={args.main_lr:g}) — VGG-A vs VGG-A-BN",
        save_path=os.path.join(out, "gradient_predictiveness_bn_vs_no_bn.png"),
        smooth_window=30,
    )

    # ---- 2.3.3  β-smoothness  (single LR, smoothed) ----
    plot_metric_comparison(
        main_histories, "max_grad_diff_over_distance",
        ylabel=r"max ‖∇L diff‖ / ‖θ diff‖  (smoothed)",
        title=f"β-smoothness  (lr={args.main_lr:g}) — VGG-A vs VGG-A-BN",
        save_path=os.path.join(out, "beta_smoothness_bn_vs_no_bn.png"),
        smooth_window=30,
    )

    # ---- Combined 3-panel dashboard ----
    plot_combined_dashboard(
        loss_min_no_bn=min_no_bn, loss_max_no_bn=max_no_bn,
        loss_min_bn=min_bn, loss_max_bn=max_bn,
        gp_hist_no_bn=main_histories["VGG-A"]["grad_predictiveness"],
        gp_hist_bn=main_histories["VGG-A-BN"]["grad_predictiveness"],
        smooth_hist_no_bn=main_histories["VGG-A"]["max_grad_diff_over_distance"],
        smooth_hist_bn=main_histories["VGG-A-BN"]["max_grad_diff_over_distance"],
        save_path=os.path.join(out, "combined_landscape_dashboard.png"),
        smooth_window=30,
    )

    # ---- Training curves ----
    plot_training_curves(main_histories, os.path.join(out, "training_curves_bn_vs_no_bn.png"))

    # ---- Per-LR validation curves  (all LRs on one figure) ----
    plot_per_lr_validation_curves(
        lrs, no_bn_histories, bn_histories,
        os.path.join(out, "per_lr_validation_curves.png"),
    )

    # ---- LR vs test accuracy bar chart ----
    plot_lr_test_bars(
        lrs, no_bn_histories, bn_histories, no_bn_models, bn_models,
        test_loader, nn.CrossEntropyLoss(), device,
        os.path.join(out, "lr_test_accuracy_bars.png"),
    )

    # ---- Test-set evaluation  (all LRs) ----
    criterion = nn.CrossEntropyLoss()
    test_rows = []
    for label, model_cls, histories, models in [
        ("VGG-A", VGG_A, no_bn_histories, no_bn_models),
        ("VGG-A-BN", VGG_BatchNorm, bn_histories, bn_models),
    ]:
        for lr in lrs:
            model = models[lr]
            history = histories[lr]
            test_loss, test_acc = evaluate_loss_and_accuracy(model, test_loader, criterion, device)
            test_rows.append({
                "model": label,
                "lr": lr,
                "params": get_number_of_parameters(model_cls()),
                "best_val_acc": round(max(history["epoch_val_acc"]), 6),
                "last_val_acc": round(history["epoch_val_acc"][-1], 6),
                "test_acc": round(test_acc, 6),
                "test_loss": round(test_loss, 6),
                "last_train_loss": round(history["epoch_train_loss"][-1], 6),
                "epochs_ran": len(history["epoch"]),
            })
    write_summary_csv(os.path.join(out, "per_lr_results.csv"), test_rows)

    # ---- Main-lr summary CSV  (with landscape metrics) ----
    gp_no_bn_stats = compute_metric_stats(no_bn_seqs["grad_predictiveness"])
    gp_bn_stats = compute_metric_stats(bn_seqs["grad_predictiveness"])
    smooth_no_bn_stats = compute_metric_stats(no_bn_seqs["max_grad_diff_over_distance"])
    smooth_bn_stats = compute_metric_stats(bn_seqs["max_grad_diff_over_distance"])

    rows = []
    for name, model_cls, history, gp_stats, smooth_stats, models in [
        ("VGG-A", VGG_A, main_histories["VGG-A"], gp_no_bn_stats, smooth_no_bn_stats, no_bn_models),
        ("VGG-A-BN", VGG_BatchNorm, main_histories["VGG-A-BN"], gp_bn_stats, smooth_bn_stats, bn_models),
    ]:
        main_model = models[args.main_lr]
        test_loss, test_acc = evaluate_loss_and_accuracy(main_model, test_loader, criterion, device)
        rows.append({
            "model": name,
            "params": get_number_of_parameters(model_cls()),
            "best_val_acc": max(history["epoch_val_acc"]),
            "last_val_acc": history["epoch_val_acc"][-1],
            "last_train_loss": history["epoch_train_loss"][-1],
            "last_val_loss": history["epoch_val_loss"][-1],
            "test_acc": round(test_acc, 6),
            "test_loss": round(test_loss, 6),
            "grad_predictiveness_mean": round(gp_stats["mean"], 6),
            "grad_predictiveness_median": round(gp_stats["median"], 6),
            "grad_predictiveness_std": round(gp_stats["std"], 6),
            "beta_smoothness_mean": round(smooth_stats["mean"], 4),
            "beta_smoothness_median": round(smooth_stats["median"], 4),
            "beta_smoothness_std": round(smooth_stats["std"], 4),
        })
    write_summary_csv(os.path.join(out, "summary.csv"), rows)
    print(f"Saved task-2 outputs to {out}")


if __name__ == "__main__":
    main()
