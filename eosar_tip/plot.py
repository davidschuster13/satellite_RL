"""Publication figures for the EO–SAR tip-and-cue paper. Heuristic names only."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_COLORS = {
    "random": "#7f7f7f",
    "eo_greedy": "#d62728",
    "sar_greedy": "#9467bd",
    "phenomenology_no_tip": "#17becf",
    "phenomenology_heuristic": "#1f77b4",
    "privileged_oracle": "#bcbd22",
    "shared_ppo": "#2ca02c",
}

METHOD_LABELS = {
    "random": "Random",
    "eo_greedy": "EO-only greedy",
    "sar_greedy": "SAR-only greedy",
    "phenomenology_no_tip": "Both sensors, no tip",
    "phenomenology_heuristic": "Phenomenology (tip-and-cue)",
    "privileged_oracle": "Privileged oracle",
    "shared_ppo": "Shared-policy PPO (trained)",
}

PRESET_LABELS = {"clear": "CLEAR", "mixed": "MIXED", "heavy": "HEAVY"}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_preset_comparison(table: Dict[str, Dict[str, dict]], out: Path):
    """Grouped bars: successes/ep and quality-weighted collects. Heuristics only."""
    presets = ["clear", "mixed", "heavy"]
    methods = [
        "eo_greedy",
        "sar_greedy",
        "phenomenology_heuristic",
        "privileged_oracle",
    ]
    x = np.arange(len(presets))
    width = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for ax, key, ylabel, title in (
        (axes[0], "successes_per_episode", "Successful collects / episode", "Collect throughput"),
        (axes[1], "quality_per_episode", "Quality-weighted collects / episode", "EO-weighted quality"),
    ):
        for i, m in enumerate(methods):
            ys = [table[p][m][key] for p in presets]
            ax.bar(
                x + (i - 1.5) * width, ys, width,
                color=METHOD_COLORS[m], label=METHOD_LABELS[m],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([PRESET_LABELS[p] for p in presets])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("EO–SAR heuristics (not PPO)", y=1.02, fontsize=11)
    fig.tight_layout()
    _save(fig, out)


def plot_cloud_sensitivity(xs: List[float], series: Dict[str, List[float]], out: Path):
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for method, ys in series.items():
        ax.plot(
            xs, ys, marker="o", lw=2.2,
            color=METHOD_COLORS.get(method, "k"),
            label=METHOD_LABELS.get(method, method),
        )
    ax.axvline(0.35, ls="--", lw=1.0, color="0.5", label="EO cloud threshold")
    ax.set_xlabel("Mean cloud opacity")
    ax.set_ylabel("Successful collects / episode")
    ax.set_title("Cloud sensitivity — heuristics (not PPO)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, out)


def plot_ablation(means: Dict[str, float], out: Path, title: str = "Ablation — MIXED"):
    names = list(means.keys())
    vals = [means[k] for k in names]
    colors = [METHOD_COLORS.get(k, "#4c78a8") for k in names]
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    bars = ax.bar([METHOD_LABELS.get(k, k) for k in names], vals, color=colors)
    ax.set_ylabel("Successful collects / episode")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ymax = max(vals) if vals else 1.0
    ax.set_ylim(0, ymax * 1.18)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2, v + 0.03 * ymax,
            f"{v:.1f}", ha="center", fontsize=9, fontweight="bold",
        )
    plt.xticks(rotation=18, ha="right")
    fig.tight_layout()
    _save(fig, out)


def plot_example_rollout(frames: List[dict], out: Path, n_sites: int = 3):
    if not frames:
        return
    steps = [f["step"] for f in frames]
    fig, axes = plt.subplots(4, 1, figsize=(9.0, 8.2), sharex=True)
    ax = axes[0]
    clouds = np.stack([f["clouds"] for f in frames], axis=0)
    for t in range(min(n_sites, clouds.shape[1])):
        ax.plot(steps, clouds[:, t], lw=1.5, label=f"AOI {t}")
    ax.axhline(0.35, ls="--", color="k", lw=1.0, label="EO threshold")
    ax.set_ylabel("Cloud opacity")
    ax.set_title("Example MIXED rollout — phenomenology heuristic")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=4)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.step(steps, [f["eo_ok"] for f in frames], where="post", lw=1.6, color="#2ca02c", label="EO success")
    ax.step(steps, [f["eo_fail"] for f in frames], where="post", lw=1.4, color="#d62728", label="EO cloud-fail")
    ax.set_ylabel("EO events")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.step(steps, [f["sar_ok"] for f in frames], where="post", lw=1.6, color="#9467bd", label="SAR success")
    ax.set_ylabel("SAR events")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    ax = axes[3]
    ax.step(steps, [f["tips"] for f in frames], where="post", lw=1.6, color="#1f77b4", label="Tips")
    ax.set_ylabel("Tips")
    ax.set_xlabel("Step (60 s)")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, out)


def plot_training_curves(hist, out: Path, hlines=None):
    """PPO successes/ep and return. Iter 0 = untrained weights. No heuristic aliases."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    pts = [
        (r["iter"], r["successes_per_episode"])
        for r in hist
        if r.get("successes_per_episode") == r.get("successes_per_episode")
    ]
    ax = axes[0]
    if pts:
        xs, ys = zip(*pts)
        ax.plot(
            xs, ys, lw=2.2, marker="o", markersize=4,
            color=METHOD_COLORS["shared_ppo"], label=METHOD_LABELS["shared_ppo"],
        )
    if hlines:
        for name, val in hlines.items():
            ax.axhline(
                val, ls="--", lw=1.2,
                color=METHOD_COLORS.get(name, "k"),
                label=METHOD_LABELS.get(name, name),
            )
    ax.set_xlabel("PPO iteration (0 = untrained weights)")
    ax.set_ylabel("Successful collects / episode")
    ax.set_title("Collects while training — MIXED")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

    ax2 = axes[1]
    rpts = [(r["iter"], r["return"]) for r in hist if r.get("return") == r.get("return")]
    if rpts:
        xs, ys = zip(*rpts)
        ax2.plot(
            xs, ys, lw=2.2, marker="o", markersize=4,
            color=METHOD_COLORS["shared_ppo"], label=METHOD_LABELS["shared_ppo"],
        )
    ax2.set_xlabel("PPO iteration")
    ax2.set_ylabel("Episode return")
    ax2.set_title("RLlib episode return")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out)
