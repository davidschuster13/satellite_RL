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
    "fusion_only": "#aec7e8",
    "coast_only": "#ffbb78",
    "local_greedy_with_coast": "#e377c2",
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
    "hier_heuristic": "Hier. heuristic (fusion+coast)",
    "fusion_only": "Fusion only (no coast)",
    "coast_only": "Coast only (no fusion)",
    "local_greedy_with_coast": "Local greedy + coast",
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

def plot_hard_comparison(means: Dict[str, float], out: Path, title: str = "HARD preset — mean custody"):
    """Bar chart for the main HARD heuristic (and optional PPO) comparison."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    # Stable display order
    order = [k for k in (
        "greedy", "local_greedy_with_coast", "coast_only", "fusion_only",
        "hier_heuristic", "auction", "privileged",
        "random", "shared_ppo", "hier_comm",
    ) if k in means]
    if not order:
        order = list(means.keys())
    names = [METHOD_LABELS.get(k, k) for k in order]
    vals = [100.0 * float(means[k]) for k in order]
    colors = [METHOD_COLORS.get(k, "#4c78a8") for k in order]
    bars = ax.bar(names, vals, color=colors, alpha=0.9)
    ax.set_ylabel("Mean custody (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 1.5,
            f"{v:.1f}%",
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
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


# Okabe–Ito, shared by every paper figure.
PAPER_COLORS = {
    "random": "#666666",
    "local_greedy": "#D55E00",
    "local_greedy_coast": "#CC79A7",
    "fusion_only": "#56B4E9",
    "coast_only": "#E69F00",
    "hierarchical_heuristic": "#0072B2",
    "local_ppo": "#332288",
    "hierarchical_ppo": "#009E73",
    "privileged_geometry": "#000000",
}

PAPER_LABELS = {
    "random": "Random",
    "local_greedy": "Local greedy",
    "local_greedy_coast": "Greedy + coast",
    "fusion_only": "Fusion only",
    "coast_only": "Coast only",
    "hierarchical_heuristic": "Hier. heuristic",
    "local_ppo": "Local PPO",
    "hierarchical_ppo": "Hier. PPO",
    "privileged_geometry": "Privileged",
}

MAIN_ORDER = (
    "random",
    "local_greedy",
    "local_greedy_coast",
    "fusion_only",
    "coast_only",
    "hierarchical_heuristic",
    "local_ppo",
    "hierarchical_ppo",
    "privileged_geometry",
)

ABLATION_ORDER = (
    "local_greedy",
    "local_greedy_coast",
    "fusion_only",
    "coast_only",
    "hierarchical_heuristic",
)


def _paper_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#b0b0b0", lw=0.4, alpha=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)


def _save_paper(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_paper_bars(rows: Dict[str, dict], order, path: Path, figsize):
    """Mean custody bars. Error bars are the 95% Student-t interval."""
    _paper_rc()
    fig, ax = plt.subplots(figsize=figsize)
    keys = [k for k in order if k in rows]
    x = np.arange(len(keys))
    means, yerr, colors = [], [[], []], []
    for k in keys:
        r = rows[k]
        m = 100.0 * float(r["custody_mean"])
        lo = 100.0 * float(r["custody_ci95_low"])
        hi = 100.0 * float(r["custody_ci95_high"])
        means.append(m)
        yerr[0].append(max(0.0, m - lo))
        yerr[1].append(max(0.0, hi - m))
        colors.append(PAPER_COLORS.get(k, "#333333"))
    ax.bar(
        x, means, width=0.72, color=colors,
        edgecolor="#222222", linewidth=0.4, zorder=2,
        yerr=yerr, capsize=2.2,
        error_kw={"ecolor": "#222222", "elinewidth": 0.7, "capthick": 0.7, "zorder": 3},
    )
    ax.set_xticks(x)
    ax.set_xticklabels([PAPER_LABELS.get(k, k) for k in keys], rotation=28, ha="right")
    ax.set_ylabel("Custody (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.6, len(keys) - 0.4)
    _style_ax(ax)
    fig.tight_layout(pad=0.3)
    _save_paper(fig, path)


def plot_paper_training(
    histories: Dict[str, List[Dict]],
    hlines: Dict[str, float],
    path: Path,
    eval_points: Optional[Dict[str, List[Dict]]] = None,
):
    """Left: selection custody. Right: training episode return.

    ``eval_points`` are later evaluations of saved checkpoints. They are
    drawn as stars and are not connected, because intermediate weights
    were not saved.
    """
    _paper_rc()
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.05))
    ax, ax2 = axes
    for name, rows in histories.items():
        color = PAPER_COLORS.get(name, "#333333")
        label = PAPER_LABELS.get(name, name)
        xs, ys = [], []
        for r in rows:
            c = r.get("selection_custody", r.get("custody"))
            if c is None or c != c:
                continue
            xs.append(int(r["iter"]))
            ys.append(100.0 * float(c))
        if xs:
            ax.plot(xs, ys, color=color, lw=1.4, marker="o", ms=3.2, label=label, zorder=3)
        rx, ry = [], []
        for r in rows:
            v = r.get("return")
            if v is None or v != v:
                continue
            rx.append(int(r["iter"]))
            ry.append(float(v))
        if rx:
            ax2.plot(rx, ry, color=color, lw=1.4, label=label, zorder=3)
    if eval_points:
        for name, pts in eval_points.items():
            color = PAPER_COLORS.get(name, "#333333")
            xs = [int(p["iter"]) for p in pts]
            ys = [100.0 * float(p["custody"]) for p in pts]
            lo = [100.0 * float(p["lo"]) for p in pts]
            hi = [100.0 * float(p["hi"]) for p in pts]
            yerr = np.vstack([
                [max(0.0, y - a) for y, a in zip(ys, lo)],
                [max(0.0, b - y) for y, b in zip(ys, hi)],
            ])
            ax.errorbar(
                xs, ys, yerr=yerr, fmt="*", color=color,
                ms=8, mew=0.4, mec="#222222",
                elinewidth=0.7, capsize=2, capthick=0.7,
                linestyle="none", zorder=4,
                label=PAPER_LABELS.get(name, name) + " eval",
            )
    for name, val in hlines.items():
        ax.axhline(
            100.0 * float(val), color=PAPER_COLORS.get(name, "#333333"),
            ls=(0, (3, 1.5)), lw=1.0, label=PAPER_LABELS.get(name, name), zorder=2,
        )
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Selection custody (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0.5, 20.5)
    ax.set_xticks([1, 5, 10, 15, 20])
    _style_ax(ax)
    ax.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28),
        ncol=2, handlelength=1.8, columnspacing=0.8,
    )

    ax2.set_xlabel("Training iteration")
    ax2.set_ylabel("Episode return")
    ax2.set_xlim(0.5, 20.5)
    ax2.set_xticks([1, 5, 10, 15, 20])
    _style_ax(ax2)
    ax2.legend(frameon=False, loc="upper left", handlelength=1.6)
    fig.tight_layout(pad=0.35)
    fig.subplots_adjust(bottom=0.34)
    _save_paper(fig, path)


def plot_paper_fp(series: Dict[str, List[dict]], path: Path):
    """Custody versus false-positive rate. Error bars are the 95% CI."""
    _paper_rc()
    fig, ax = plt.subplots(figsize=(3.45, 2.85))
    for name, rows in series.items():
        rows = sorted(rows, key=lambda r: float(r["false_positive_rate"]))
        xs = [float(r["false_positive_rate"]) for r in rows]
        ys = [100.0 * float(r["custody_mean"]) for r in rows]
        lo = [100.0 * float(r["custody_ci95_low"]) for r in rows]
        hi = [100.0 * float(r["custody_ci95_high"]) for r in rows]
        yerr = np.vstack([
            [max(0.0, y - a) for y, a in zip(ys, lo)],
            [max(0.0, b - y) for y, b in zip(ys, hi)],
        ])
        ax.errorbar(
            xs, ys, yerr=yerr,
            color=PAPER_COLORS.get(name, "#333333"),
            lw=1.4, marker="o", ms=3.5, capsize=2,
            elinewidth=0.7, capthick=0.7,
            label=PAPER_LABELS.get(name, name),
        )
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("Custody (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.04, 0.92)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.85])
    _style_ax(ax)
    ax.legend(frameon=False, loc="lower left", handlelength=1.6)
    fig.tight_layout(pad=0.3)
    _save_paper(fig, path)


def plot_paper_scalability(series: Dict[str, List[dict]], path: Path):
    """Custody versus constellation size. Error bars are the 95% CI.

    Target counts follow EnvConfig.targets_for_sats: 2, 3, and 4 targets
    at N = 4, 8, and 12.
    """
    _paper_rc()
    fig, ax = plt.subplots(figsize=(3.5, 3.15))
    for name, rows in series.items():
        rows = sorted(rows, key=lambda r: int(r["num_sats"]))
        xs = [int(r["num_sats"]) for r in rows]
        ys = [100.0 * float(r["custody_mean"]) for r in rows]
        lo = [100.0 * float(r["custody_ci95_low"]) for r in rows]
        hi = [100.0 * float(r["custody_ci95_high"]) for r in rows]
        yerr = np.vstack([
            [max(0.0, y - a) for y, a in zip(ys, lo)],
            [max(0.0, b - y) for y, b in zip(ys, hi)],
        ])
        ax.errorbar(
            xs, ys, yerr=yerr,
            color=PAPER_COLORS.get(name, "#333333"),
            lw=1.4, marker="o", ms=4.0, capsize=2,
            elinewidth=0.7, capthick=0.7,
            label=PAPER_LABELS.get(name, name),
        )
    ax.set_xlabel("Number of satellites")
    ax.set_ylabel("Custody (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks([4, 8, 12])
    ax.set_xlim(2.5, 13.5)
    _style_ax(ax)
    ax.legend(frameon=False, loc="lower left", handlelength=1.6)
    fig.tight_layout(pad=0.35)
    fig.subplots_adjust(bottom=0.22)
    fig.text(
        0.5, 0.02,
        "Targets scale as 2, 3, and 4 for N = 4, 8, and 12.",
        ha="center", va="bottom", fontsize=7.5,
    )
    _save_paper(fig, path)


def _track_segments(lons, lats, jump_deg: float = 25.0):
    """Split a ground track where longitude wraps."""
    segs = []
    xs, ys = [], []
    prev = None
    for lon, lat in zip(lons, lats):
        lon = float(lon)
        lat = float(lat)
        if prev is not None and abs(lon - prev) > jump_deg:
            if len(xs) > 1:
                segs.append((np.asarray(xs), np.asarray(ys)))
            xs, ys = [], []
        xs.append(lon)
        ys.append(lat)
        prev = lon
    if len(xs) > 1:
        segs.append((np.asarray(xs), np.asarray(ys)))
    return segs


def _held_spans(flags):
    spans = []
    start = None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(flags)))
    return spans


def plot_paper_rollout(env, path: Path):
    """Ground tracks and per-target custody intervals for one episode."""
    log = env.track_log
    if not log:
        return
    _paper_rc()
    target_colors = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]
    fig, axes = plt.subplots(
        2, 1, figsize=(7.05, 4.35), gridspec_kw={"height_ratios": [1.7, 1.0]},
    )
    ax, ax2 = axes
    sat_labeled = False
    for s in range(env.num_sats):
        lats = [row[1][s] for row in log]
        lons = [row[2][s] for row in log]
        for xs, ys in _track_segments(lons, lats):
            ax.plot(
                xs, ys, color="#8d8d8d", lw=0.7, zorder=1,
                label="Satellites" if not sat_labeled else None,
            )
            sat_labeled = True
    for t in range(env.num_targets):
        lats = [row[3][t] for row in log]
        lons = [row[4][t] for row in log]
        color = target_colors[t % len(target_colors)]
        label = f"Target {t + 1}"
        first = True
        for xs, ys in _track_segments(lons, lats, jump_deg=40.0):
            ax.plot(
                xs, ys, color=color, lw=1.6, zorder=3,
                label=label if first else None,
            )
            first = False
        ax.scatter([lons[0]], [lats[0]], s=16, color=color, marker="o", zorder=4, linewidths=0)
        ax.scatter([lons[-1]], [lats[-1]], s=22, color=color, marker="s", zorder=4, linewidths=0)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-60, 60)
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    _style_ax(ax)
    ax.legend(frameon=False, loc="upper right", handlelength=1.6, ncol=1)

    steps = np.array([row[0] for row in log], dtype=float)
    for t in range(env.num_targets):
        flags = [int(row[5][t]) != -1 for row in log]
        color = target_colors[t % len(target_colors)]
        ax2.barh(
            t, width=float(steps[-1] - steps[0] + 1), left=float(steps[0] - 0.5),
            height=0.64, color="#f2f2f2", zorder=1,
        )
        for a, b in _held_spans(flags):
            left = steps[a] - 0.5
            right = steps[-1] + 0.5 if b >= len(steps) else steps[b] - 0.5
            ax2.barh(t, width=right - left, left=left, height=0.64, color=color, zorder=2)
    ax2.set_yticks(range(env.num_targets))
    ax2.set_yticklabels([f"Target {t + 1}" for t in range(env.num_targets)])
    ax2.set_xlabel("Time (min)")
    ax2.set_ylabel("Custody")
    ax2.set_xlim(steps[0] - 0.5, steps[-1] + 0.5)
    ax2.set_ylim(-0.6, env.num_targets - 0.4)
    _style_ax(ax2)
    ax2.grid(axis="y", visible=False)
    fig.tight_layout(pad=0.4)
    _save_paper(fig, path)
