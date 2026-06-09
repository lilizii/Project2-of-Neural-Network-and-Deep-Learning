"""
Re-plot loss landscape figures using saved .npy data.
Zero training — reads only .npy files.

Usage:
    python replot_loss_landscape.py
    python replot_loss_landscape.py --lrs 0.001,0.0001,0.0005 --step-interval 30
"""
import argparse
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _trim(arr):
    """Strip leading/trailing NaN."""
    finite = np.isfinite(arr)
    if not np.any(finite):
        return arr, np.arange(len(arr))
    first = int(np.argmax(finite))
    last = len(arr) - int(np.argmax(finite[::-1]))
    return arr[first:last], np.arange(first, last)


def _moving_average(arr, window):
    if window <= 1 or len(arr) < window:
        return arr
    return np.convolve(arr, np.ones(window) / window, mode="valid")


def downsample(arr, interval):
    """Take every `interval`-th element."""
    if interval <= 1:
        return arr
    return arr[::interval]


def load_step_losses(input_dir, label, lr_str):
    path = os.path.join(input_dir, f"{label}_lr{lr_str}_step_losses.npy")
    if not os.path.exists(path):
        return None
    raw = np.load(path)
    finite = np.isfinite(raw)
    if not np.any(finite):
        return None
    return raw


def compute_envelope(sequences):
    max_len = max(len(s) for s in sequences)
    padded = np.full((len(sequences), max_len), np.nan, dtype=np.float64)
    for i, seq in enumerate(sequences):
        padded[i, :len(seq)] = seq
    return np.nanmin(padded, axis=0), np.nanmax(padded, axis=0)


# ---------------------------------------------------------------------------
#  Plotting
# ---------------------------------------------------------------------------

def plot_loss_landscape(min_nb, max_nb, min_bn, max_bn, save_path, step_interval=30):
    """Step-level envelope, downsampled for readability."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for min_arr, max_arr, color, label in [
        (min_nb, max_nb, "#d62728", "VGG-A"),
        (min_bn, max_bn, "#1f77b4", "VGG-A-BN"),
    ]:
        mv, steps = _trim(min_arr)
        Mv, _ = _trim(max_arr)
        mv = downsample(mv, step_interval)
        Mv = downsample(Mv, step_interval)
        s = downsample(steps, step_interval)

        ax.plot(s, mv, color=color, linewidth=1.2, label=f"{label}  min")
        ax.plot(s, Mv, color=color, linewidth=1.2, linestyle="--", label=f"{label}  max")
        ax.fill_between(s, mv, Mv, color=color, alpha=0.15)

    ax.set_xlabel("Training step")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Loss landscape")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle("VGG-A vs VGG-A-BN — loss landscape", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_metric_single_lr(metric_key, input_dir, lr, ylabel, title, save_path,
                          step_interval=30, smooth_window=0):
    """Single-LR per-step metric, downsampled + optional smoothing."""
    fig, ax = plt.subplots(figsize=(10, 5))

    for label, color in [("VGG-A", "#d62728"), ("VGG-A-BN", "#1f77b4")]:
        path = os.path.join(input_dir, f"{label}_lr{lr}_{metric_key}.npy")
        if not os.path.exists(path):
            continue
        raw = np.load(path)
        finite = np.isfinite(raw)
        if not np.any(finite):
            continue
        raw[~finite] = np.nan
        vals, steps = _trim(raw)
        if smooth_window > 0 and len(vals) > smooth_window:
            vals = _moving_average(vals, smooth_window)
        vals = downsample(vals, step_interval)
        s = downsample(steps, step_interval)
        ax.plot(s, vals, color=color, linewidth=1.2, label=label)

    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_combined_dashboard(
    min_nb, max_nb, min_bn, max_bn,
    metric_key_gp, metric_key_smooth, input_dir, lr,
    save_path, step_interval=30, smooth_window=0,
):
    """3-panel dashboard, downsampled."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Panel 1: Loss envelope
    ax = axes[0]
    for min_arr, max_arr, color, label in [
        (min_nb, max_nb, "#d62728", "VGG-A"),
        (min_bn, max_bn, "#1f77b4", "VGG-A-BN"),
    ]:
        mv, steps = _trim(min_arr)
        Mv, _ = _trim(max_arr)
        mv = downsample(mv, step_interval)
        Mv = downsample(Mv, step_interval)
        s = downsample(steps, step_interval)
        ax.plot(s, mv, color=color, linewidth=1.0, label=f"{label} min")
        ax.plot(s, Mv, color=color, linewidth=1.0, linestyle="--", label=f"{label} max")
        ax.fill_between(s, mv, Mv, color=color, alpha=0.12)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss")
    ax.set_title("(a) Loss landscape")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # Panels 2 & 3
    for panel_idx, (metric_key, ylabel, title) in enumerate([
        (metric_key_gp, "Cosine similarity", "(b) Gradient predictiveness"),
        (metric_key_smooth, r"max ‖∇L diff‖ / ‖θ diff‖", "(c) β-smoothness"),
    ]):
        ax = axes[panel_idx + 1]
        for label, color in [("VGG-A", "#d62728"), ("VGG-A-BN", "#1f77b4")]:
            path = os.path.join(input_dir, f"{label}_lr{lr}_{metric_key}.npy")
            if not os.path.exists(path):
                continue
            raw = np.load(path)
            finite = np.isfinite(raw)
            if not np.any(finite):
                continue
            raw[~finite] = np.nan
            vals, steps = _trim(raw)
            if smooth_window > 0 and len(vals) > smooth_window:
                vals = _moving_average(vals, smooth_window)
            vals = downsample(vals, step_interval)
            s = downsample(steps, step_interval)
            ax.plot(s, vals, color=color, linewidth=1.0, label=label)
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "BN effect on optimization landscape",
        fontsize=11, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Re-plot loss landscape from .npy — zero training")
    p.add_argument("--input-dir", default="outputs/task2_losslandscape/task2_bn")
    p.add_argument("--output-dir", default=None, help="Default = input-dir")
    p.add_argument("--lrs", default="0.001,0.0001,0.0005",
                   help="LRs to INCLUDE (exclude diverged, default excludes 0.003)")
    p.add_argument("--step-interval", type=int, default=30,
                   help="Take every Nth step  (default 30, ~234 points per 7000-step run)")
    p.add_argument("--smooth-window", type=int, default=0,
                   help="Moving-average window in steps before downsampling  (0 = none)")
    args = p.parse_args()

    out_dir = args.output_dir if args.output_dir else args.input_dir
    os.makedirs(out_dir, exist_ok=True)
    lrs_used = [x.strip() for x in args.lrs.split(",") if x.strip()]
    main_lr = lrs_used[0]

    print(f"LRs included:  {lrs_used}")
    print(f"Main LR:       {main_lr}")
    print(f"Step interval: step-level")

    # ---- Load step losses ----
    no_bn_seqs, bn_seqs = [], []
    for lr_str in lrs_used:
        nb = load_step_losses(args.input_dir, "VGG-A", lr_str)
        bn = load_step_losses(args.input_dir, "VGG-A-BN", lr_str)
        if nb is not None:
            no_bn_seqs.append(nb)
            vals = nb[np.isfinite(nb)]
            print(f"  VGG-A      lr={lr_str}: {len(nb)} steps, range=[{vals.min():.4f}, {vals.max():.4f}]")
        if bn is not None:
            bn_seqs.append(bn)
            vals = bn[np.isfinite(bn)]
            print(f"  VGG-A-BN   lr={lr_str}: {len(bn)} steps, range=[{vals.min():.4f}, {vals.max():.4f}]")

    if not no_bn_seqs or not bn_seqs:
        print("ERROR: no valid data!")
        return

    min_nb, max_nb = compute_envelope(no_bn_seqs)
    min_bn, max_bn = compute_envelope(bn_seqs)

    # ---- Plot ----
    plot_loss_landscape(
        min_nb, max_nb, min_bn, max_bn,
        os.path.join(out_dir, "loss_landscape_bn_vs_no_bn.png"),
        step_interval=args.step_interval,
    )

    plot_metric_single_lr(
        "grad_predictiveness", args.input_dir, main_lr,
        ylabel="Cosine similarity",
        title=f"Gradient predictiveness  (lr={main_lr})",
        save_path=os.path.join(out_dir, "gradient_predictiveness_bn_vs_no_bn.png"),
        step_interval=args.step_interval, smooth_window=args.smooth_window,
    )

    plot_metric_single_lr(
        "max_grad_diff_over_distance", args.input_dir, main_lr,
        ylabel=r"max ‖∇L diff‖ / ‖θ diff‖",
        title=f"β-smoothness  (lr={main_lr})",
        save_path=os.path.join(out_dir, "beta_smoothness_bn_vs_no_bn.png"),
        step_interval=args.step_interval, smooth_window=args.smooth_window,
    )

    plot_combined_dashboard(
        min_nb, max_nb, min_bn, max_bn,
        "grad_predictiveness", "max_grad_diff_over_distance",
        args.input_dir, main_lr,
        os.path.join(out_dir, "combined_landscape_dashboard.png"),
        step_interval=args.step_interval, smooth_window=args.smooth_window,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
