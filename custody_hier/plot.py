"""Publication figures for the hierarchical custody paper."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHOD_COLORS = {
    "greedy": "#d62728",
    "random": "#7f7f7f",
    "ippo": "#ff7f0e",
    "shared_ppo": "#8c564b",
    "centralized_ppo": "#9467bd",
    "auction": "#17becf",
    "hier_heuristic": "#1f77b4",
    "privileged": "#bcbd22",
    "hier_comm": "#2ca02c",
}

METHOD_LABELS = {
    "greedy": "Greedy (local heuristic)",
    "random": "Random",
    "ippo": "Independent PPO (trained)",
    "shared_ppo": "Shared-policy PPO (trained)",
    "centralized_ppo": "Centralized PPO (trained)",
    "auction": "Graph auction (heuristic)",
    "hier_heuristic": "Hier. heuristic (graph)",
    "privileged": "Privileged oracle (heuristic)",
    "hier_comm": "Hier. + comm-graph PPO (trained)",
    "hier_no_comm_limit": "Hier. heuristic, global ISL",
    "hier_no_noise": "Hier. heuristic, no clutter",
    "greedy_no_noise": "Greedy, no clutter",
}


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(histories: Dict[str, List[Dict]], out: Path, hlines: Optional[Dict[str, float]] = None):
    """Plot measured PPO custody vs iteration. No placeholder constants."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax = axes[0]
    for method, rows in histories.items():
        pts = [(r["iter"], r["custody"]) for r in rows if r.get("custody") == r.get("custody")]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(
            xs, [100 * y for y in ys],
            lw=2.2, marker="o", markersize=4,
            color=METHOD_COLORS.get(method, "k"),
            label=METHOD_LABELS.get(method, method),
        )
    if hlines:
        for name, val in hlines.items():
            ax.axhline(100 * val, ls="--", lw=1.2, color=METHOD_COLORS.get(name, "k"),
                       label=METHOD_LABELS.get(name, name))
    ax.set_xlabel("PPO iteration (0 = untrained weights)")
    ax.set_ylabel("Eval custody (%)")
    ax.set_title("Custody while training")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7)

    ax2 = axes[1]
    for method, rows in histories.items():
        pts = [(r["iter"], r["return"]) for r in rows if r.get("return") == r.get("return")]
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax2.plot(
            xs, ys, lw=2.2, marker="o", markersize=4,
            color=METHOD_COLORS.get(method, "k"),
            label=METHOD_LABELS.get(method, method),
        )
    ax2.set_xlabel("PPO iteration")
    ax2.set_ylabel("Episode return")
    ax2.set_title("RLlib episode return")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out)


def plot_gap_vs_x(series: Dict[str, List], xs: List, xlabel: str, title: str, out: Path):
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for method, ys in series.items():
        ax.plot(
            xs, [100 * y for y in ys],
            marker="o", lw=2.2,
            color=METHOD_COLORS.get(method, "k"),
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean custody (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    _save(fig, out)


def plot_scalability(series: Dict[str, List], ns: List[int], out: Path):
    plot_gap_vs_x(series, ns, "Number of satellites", "Scalability: custody vs constellation size", out)


def plot_ablation_bars(means: Dict[str, float], out: Path, title: str = "Ablation — HARD setting"):
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    names = list(means.keys())
    vals = [100 * means[k] for k in names]
    colors = [METHOD_COLORS.get(k, "#4c78a8") for k in names]
    bars = ax.bar([METHOD_LABELS.get(k, k) for k in names], vals, color=colors, alpha=0.9)
    ax.set_ylabel("Mean custody (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
    plt.xticks(rotation=18, ha="right")
    _save(fig, out)


def plot_rollout_tracks(env, out: Path):
    log = env.track_log
    if not log:
        return
    fig, axes = plt.subplots(2, 1, figsize=(8.0, 7.0), gridspec_kw={"height_ratios": [2.2, 1]})
    ax = axes[0]
    for s in range(env.num_sats):
        lats = [row[1][s] for row in log]
        lons = [row[2][s] for row in log]
        ax.plot(lons, lats, lw=1.2, label=f"sat {s}")
    for t in range(env.num_targets):
        lats = [row[3][t] for row in log]
        lons = [row[4][t] for row in log]
        ax.scatter(lons[::8], lats[::8], s=18, marker="x", label=f"tgt {t}")
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.set_title("Ground tracks")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)

    ax2 = axes[1]
    steps = [row[0] for row in log]
    for t in range(env.num_targets):
        held = [1 if row[5][t] != -1 else 0 for row in log]
        ax2.step(steps, np.array(held) + t * 1.15, where="post", lw=1.8, label=f"target {t}")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Custody (offset)")
    ax2.set_title("Custody intervals")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out)
