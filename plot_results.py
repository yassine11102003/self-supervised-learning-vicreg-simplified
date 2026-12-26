"""
Figures from the JSON logs written by train_vicreg.py and linear_probe.py.

    results/ablation_collapse.png  val diagnostics of z per epoch (std, mean |corr|, effective rank)
    results/linear_probe.png       linear-probe test accuracy (y and z) per config

With several seeds, curves show the mean and bars the min-max range.
"""

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import ABLATIONS, MODEL_CONFIG, LOSS_CONFIG, RESULTS_DIR

COLORS = {"vicreg_full": "tab:blue", "no_variance": "tab:red",
          "no_covariance": "tab:green", "random_init": "tab:gray"}
LABELS = {"vicreg_full": "VICReg (Inv + Var + Cov)", "no_variance": "No variance (Inv + Cov)",
          "no_covariance": "No covariance (Inv + Var)", "random_init": "Random init (untrained)"}


def load(pattern):
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, pattern))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def plot_collapse(train_logs):
    """Rows: embedding z (where the loss acts) and representation y (what is kept)."""
    metrics = [("std", "average std per dimension"),
               ("mean_corr", "mean |correlation| between dimensions"),
               ("eff_rank", "effective rank (log scale)")]
    spaces = [("z", "embedding z", MODEL_CONFIG["expander_out"]),
              ("y", "representation y", MODEL_CONFIG["encoder_channels"][-1])]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for row, (space, space_label, dim) in enumerate(spaces):
        for name, _, _ in ABLATIONS:
            runs = [r for r in train_logs if r["config"] == name]
            if not runs:
                continue
            for col, (key, _) in enumerate(metrics):
                ax = axes[row, col]
                values = np.array([[e["val"][space][key] for e in r["epochs"]] for r in runs])
                mean = values.mean(axis=0)
                epochs = np.arange(len(mean))
                # Collapsed z (no_variance): correlation and rank are computed on residual
                # noise of a near-constant vector, so they are drawn dotted
                noise = name == "no_variance" and space == "z" and key != "std"
                ax.plot(epochs, mean, color=COLORS[name], marker="o", markersize=3,
                        linestyle=":" if noise else "-",
                        label=f"{LABELS[name]} (n={len(runs)})" + (" [noise]" if noise else ""))
                if len(runs) > 1:
                    ax.fill_between(epochs, values.min(axis=0), values.max(axis=0),
                                    color=COLORS[name], alpha=0.2)
        axes[row, 2].axhline(dim, color="gray", linestyle="--", linewidth=1, label=f"max ({dim})")
        axes[row, 2].set_yscale("log")
        for col, (_, title) in enumerate(metrics):
            axes[row, col].set_title(f"{space_label}: {title}", fontsize=10)
            axes[row, col].set_xlabel("Epoch")
    axes[0, 0].axhline(LOSS_CONFIG["gamma"], color="gray", linestyle="--", linewidth=1, label="target std γ")
    axes[0, 0].legend(fontsize=7)
    axes[0, 1].legend(fontsize=7)
    fig.suptitle("Collapse diagnostics on the validation split")
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "ablation_collapse.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def plot_probe(probe_logs):
    names = ["random_init"] + [name for name, _, _ in ABLATIONS]
    names = [n for n in names if all(n in r["models"] for r in probe_logs)]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.38
    for offset, space in [(-width / 2, "y"), (width / 2, "z")]:
        accs = np.array([[100 * r["models"][n][space]["test_acc"] for n in names] for r in probe_logs])
        mean = accs.mean(axis=0)
        x = np.arange(len(names)) + offset
        err = [mean - accs.min(axis=0), accs.max(axis=0) - mean] if len(probe_logs) > 1 else None
        bars = ax.bar(x, mean, width, yerr=err, capsize=3,
                      color=[COLORS[n] for n in names],
                      alpha=1.0 if space == "y" else 0.55,
                      label=f"{'representation y' if space == 'y' else 'embedding z'}")
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.axhline(10, color="gray", linestyle=":", linewidth=1, label="chance (10 %)")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels([LABELS[n] for n in names], rotation=12, fontsize=8)
    ax.set_ylabel("Linear-probe test accuracy (%)")
    ax.set_title(f"CIFAR-10 linear probe (n={len(probe_logs)} seed(s))")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(RESULTS_DIR, "linear_probe.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    train_logs = load("train_*.json")
    probe_logs = load("probe_seed*.json")
    if train_logs:
        plot_collapse(train_logs)
    if probe_logs:
        plot_probe(probe_logs)
    if not train_logs and not probe_logs:
        print(f"No logs in {RESULTS_DIR}/: run train_vicreg.py (and linear_probe.py) first.")
