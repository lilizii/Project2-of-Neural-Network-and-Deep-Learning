"""Generate parameter-count vs test-accuracy scatter plot from model_comparison data."""
import os, json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

runs_dir = "outputs/model_comparison_runs"
models = []

for name in os.listdir(runs_dir):
    path = os.path.join(runs_dir, name, "summary.json")
    if not os.path.exists(path):
        continue
    with open(path) as f:
        s = json.load(f)
    models.append({
        "name": s["model_name"],
        "params": s["params"],
        "test_acc": s.get("test_acc", s.get("test_top1_acc", 0)),
    })

# Short display names
display_names = {
    "cifar_convnet": "CIFARConvNet",
    "inception_lite": "InceptionLite",
    "residual": "Residual",
    "residual_se": "Residual + SE",
    "cifar_resnet18": "CIFAR-ResNet-18",
    "cifar_googlenet": "CIFAR-GoogLeNet",
    "wrn": "WRN-28-5 + SE",
}

fig, ax = plt.subplots(figsize=(10, 6))

for m in models:
    label = display_names.get(m["name"], m["name"])
    ax.scatter(m["params"] / 1e6, m["test_acc"] * 100, s=120, zorder=3,
               edgecolors="black", linewidth=0.6)
    # Offset labels to avoid overlap
    offset = (8, 12) if "WRN" in label else (5, -12) if "ConvNet" in label \
        else (5, -12) if "Residual + SE" in label else (5, 8)
    ax.annotate(label, (m["params"] / 1e6, m["test_acc"] * 100),
                textcoords="offset points", xytext=offset, fontsize=9,
                arrowprops=dict(arrowstyle="->", color="gray", lw=0.6))

ax.set_xlabel("Number of parameters (M)", fontsize=12)
ax.set_ylabel("Test accuracy (%)", fontsize=12)
ax.set_title("CIFAR-10: Parameter count vs. test accuracy", fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)


plt.tight_layout()
out = os.path.join(runs_dir, "parameter_vs_accuracy.png")
plt.savefig(out, dpi=200)
plt.close()
print(f"Saved: {out}")

for m in sorted(models, key=lambda x: x["test_acc"], reverse=True):
    label = display_names.get(m["name"], m["name"])
    print(f"  {label:25s}  {m['params']/1e6:5.2f}M  {m['test_acc']*100:.2f}%")
