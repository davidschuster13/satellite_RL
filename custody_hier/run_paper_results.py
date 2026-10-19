"""One entry point for the revised custody-hierarchy paper tables.

HARD heuristics, optional MEDIUM, optional false-positive sweep, and the two
learned policies (shared-policy PPO and masked-attention hierarchical PPO).

Learned policies are loaded from ``results/checkpoints/<name>/{best,final}``
when that directory was written by this script. The August 2026 checkpoints
under ``custody_hier_results/ckpts`` were trained before the non-privileged
coast fix, so they are not used unless ``--allow-legacy-checkpoints`` is set.
If no usable checkpoint exists, the script trains one.

    python -m custody_hier.run_paper_results
    python -m custody_hier.run_paper_results --medium --fp-sweep
    python -m custody_hier.run_paper_results --seeds 11 22 33 44 55 --train-iters 20
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import MEDIUM, PRESETS, with_sats
from .env import make_env_for_method
from .evaluate import _heuristic_act_fn, actions_from_algo, rollout_episode

# Paper name, environment / trainer key.
HEURISTICS: Tuple[Tuple[str, str], ...] = (
    ("random", "random"),
    ("local_greedy", "greedy"),
    ("local_greedy_coast", "local_greedy_with_coast"),
    ("fusion_only", "fusion_only"),
    ("coast_only", "coast_only"),
    ("hierarchical_heuristic", "hier_heuristic"),
    ("privileged_geometry", "privileged"),
)
# Component breakdown of the hierarchical heuristic. Random and the privileged
# oracle stay in the main table and out of this ablation.
ABLATION: Tuple[str, ...] = (
    "local_greedy",
    "local_greedy_coast",
    "fusion_only",
    "coast_only",
    "hierarchical_heuristic",
)
LEARNED: Tuple[Tuple[str, str], ...] = (
    ("local_ppo", "shared_ppo"),
    ("hierarchical_ppo", "hier_comm"),
)
INTERNAL = {paper: key for paper, key in (*HEURISTICS, *LEARNED)}

# Two-sided 95% Student-t critical values, indexed by degrees of freedom.
_T95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000,
}
FP_GRID = (0.0, 0.20, 0.40, 0.60, 0.85)
REVISED_MARK = "nonprivileged-coast-v1"
LEGACY_CKPT = {
    "local_ppo": Path("custody_hier_results/ckpts/shared_ppo"),
    "hierarchical_ppo": Path("custody_hier_results/ckpts/hier_comm"),
}
COLORS = {
    "random": "#7f7f7f",
    "local_greedy": "#d62728",
    "local_greedy_coast": "#e377c2",
    "fusion_only": "#aec7e8",
    "coast_only": "#ffbb78",
    "hierarchical_heuristic": "#1f77b4",
    "privileged_geometry": "#bcbd22",
    "local_ppo": "#8c564b",
    "hierarchical_ppo": "#2ca02c",
}
LABELS = {
    "random": "Random",
    "local_greedy": "Local greedy",
    "local_greedy_coast": "Local greedy + coast",
    "fusion_only": "Fusion only",
    "coast_only": "Coast only",
    "hierarchical_heuristic": "Hierarchical heuristic",
    "privileged_geometry": "Privileged geometry",
    "local_ppo": "Local PPO",
    "hierarchical_ppo": "Hierarchical PPO",
}

CSV_FIELDS = [
    "method",
    "custody_mean",
    "custody_std",
    "custody_ci95_low",
    "custody_ci95_high",
    "episode_return_mean",
    "episode_return_std",
    "any_satellite_visibility",
    "local_true_detection_rate",
    "observable_graph_detection_rate",
    "frac_tips_coast",
    "frac_tips_fused",
    "frac_tips_neighbor",
    "n_seeds",
]


def _t95(df: int) -> float:
    if df <= 0:
        return float("nan")
    if df in _T95:
        return _T95[df]
    keys = sorted(_T95)
    for k in keys:
        if k >= df:
            return _T95[k]
    return 1.96


def _sample_std(values: Sequence[float]) -> float:
    xs = [float(v) for v in values if v == v]
    if len(xs) < 2:
        return 0.0
    return float(np.std(xs, ddof=1))


def _ci95(mean: float, std: float, n: int) -> Tuple[float, float]:
    if n < 2 or std != std:
        return float("nan"), float("nan")
    half = _t95(n - 1) * std / np.sqrt(n)
    return mean - half, mean + half


def _pool(rows: Sequence[Dict], num: str, den: str) -> float:
    nsum = float(sum(r[num] for r in rows))
    dsum = float(sum(r[den] for r in rows))
    return nsum / dsum if dsum else float("nan")


def summarize(method: str, rows: Sequence[Dict]) -> Dict[str, float]:
    """Mean, sample std, and 95% t interval across seeds. Ceilings are pooled."""
    n = len(rows)
    custody = [r["custody"] for r in rows]
    ret = [r["episode_return"] for r in rows]
    c_mean = float(np.mean(custody))
    c_std = _sample_std(custody)
    lo, hi = _ci95(c_mean, c_std, n)
    return {
        "method": method,
        "custody_mean": c_mean,
        "custody_std": c_std,
        "custody_ci95_low": lo,
        "custody_ci95_high": hi,
        "episode_return_mean": float(np.mean(ret)),
        "episode_return_std": _sample_std(ret),
        "any_satellite_visibility": _pool(rows, "n_vis_any", "n_tgt_frames"),
        "local_true_detection_rate": _pool(rows, "n_local_hit", "n_local_fov"),
        "observable_graph_detection_rate": _pool(rows, "n_graph_hit", "n_graph_fov"),
        "frac_tips_coast": _pool(rows, "n_tips_coast", "n_tips"),
        "frac_tips_fused": _pool(rows, "n_tips_fused", "n_tips"),
        "frac_tips_neighbor": _pool(rows, "n_tips_neighbor", "n_tips"),
        "n_seeds": float(n),
        "vis_std": _sample_std([r["vis_any"] for r in rows]),
        "local_std": _sample_std([r["local_true_det"] for r in rows]),
        "graph_std": _sample_std([r["graph_true_det"] for r in rows]),
    }


def evaluate_heuristic(paper_name: str, cfg, seeds: Sequence[int]) -> Dict[str, float]:
    env = make_env_for_method(INTERNAL[paper_name], cfg)
    fn = _heuristic_act_fn(INTERNAL[paper_name])
    rows = []
    for seed in seeds:
        print(f"    {paper_name} seed {seed}", flush=True)
        rows.append(rollout_episode(env, fn, seed=int(seed)))
    return summarize(paper_name, rows)


def evaluate_learned(paper_name: str, algo, cfg, seeds: Sequence[int]) -> Dict[str, float]:
    internal = INTERNAL[paper_name]
    env = make_env_for_method(internal, cfg)

    def act_fn(_env, obs):
        return actions_from_algo(algo, obs, internal, explore=False)

    rows = []
    for seed in seeds:
        print(f"    {paper_name} seed {seed}", flush=True)
        rows.append(rollout_episode(env, act_fn, seed=int(seed)))
    return summarize(paper_name, rows)


def _write_csv(path: Path, rows: Sequence[Dict], extra_fields: Sequence[str] = ()):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(extra_fields) + CSV_FIELDS
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: _cell(row.get(k)) for k in fields})


def _cell(value):
    if isinstance(value, float):
        return f"{value:.6f}"
    return value


def _pct(x: float) -> str:
    if x != x:
        return "n/a"
    return f"{100.0 * x:.1f}%"


def _pm(mean: float, std: float, scale: float = 100.0) -> str:
    if mean != mean:
        return "n/a"
    return f"{scale * mean:.1f} ± {scale * std:.1f}"


def markdown_table(rows: Sequence[Dict]) -> str:
    header = (
        "| Controller | Custody | 95% CI | Return | Any-sat vis | Local det | "
        "Graph det | Coast tips | Fused tips |"
    )
    rule = "|" + "---|" * 9
    lines = [header, rule]
    for r in rows:
        lines.append(
            "| {name} | {cust} | [{lo}, {hi}] | {ret:.1f} | {vis} | {loc} | {graph} | {coast} | {fused} |".format(
                name=LABELS.get(r["method"], r["method"]),
                cust=_pm(r["custody_mean"], r["custody_std"]),
                lo=_pct(r["custody_ci95_low"]),
                hi=_pct(r["custody_ci95_high"]),
                ret=r["episode_return_mean"],
                vis=_pct(r["any_satellite_visibility"]),
                loc=_pct(r["local_true_detection_rate"]),
                graph=_pct(r["observable_graph_detection_rate"]),
                coast=_pct(r["frac_tips_coast"]),
                fused=_pct(r["frac_tips_fused"]),
            )
        )
    return "\n".join(lines)


def latex_table(rows: Sequence[Dict], caption: str) -> str:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        r"\begin{tabular}{lccccc}",
        r"\hline",
        r"Controller & Custody (\%) & 95\% CI & Return & Coast tips (\%) & Fused tips (\%) \\",
        r"\hline",
    ]
    for r in rows:
        name = LABELS.get(r["method"], r["method"]).replace("_", r"\_")
        lo, hi = 100.0 * r["custody_ci95_low"], 100.0 * r["custody_ci95_high"]
        lines.append(
            f"{name} & {100 * r['custody_mean']:.1f} $\\pm$ {100 * r['custody_std']:.1f} "
            f"& [{lo:.1f}, {hi:.1f}] & {r['episode_return_mean']:.1f} "
            f"& {100 * r['frac_tips_coast']:.1f} & {100 * r['frac_tips_fused']:.1f} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def print_tables(title: str, rows: Sequence[Dict]):
    print(f"\n{title}\n", flush=True)
    print(markdown_table(rows), flush=True)
    print(flush=True)
    print(latex_table(rows, title), flush=True)


def bar_plot(rows: Sequence[Dict], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    names = [LABELS.get(r["method"], r["method"]) for r in rows]
    vals = [100.0 * r["custody_mean"] for r in rows]
    errs = [100.0 * r["custody_std"] for r in rows]
    colors = [COLORS.get(r["method"], "#4c78a8") for r in rows]
    bars = ax.bar(names, vals, yerr=errs, color=colors, alpha=0.9, capsize=3, ecolor="#333333")
    ax.set_ylabel("Mean custody (%)")
    ax.set_title(title)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, min(97.0, v + 2.0), f"{v:.1f}", ha="center", fontsize=8)
    plt.xticks(rotation=18, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_ceilings(path: Path, row: Dict, seeds: Sequence[int], max_steps: int):
    text = "\n".join([
        "HARD detection ceilings",
        f"Seeds: {' '.join(str(s) for s in seeds)}",
        f"Episode length: {max_steps} steps, including the initial sensor frame",
        "Measured on local_greedy (no maneuvers), so the geometry is the HARD constellation.",
        "The graph rate is the non-privileged fusion + coast rule on a private track.",
        "Means are pooled over sensor frames. ± is the sample standard deviation across seeds.",
        "",
        f"any_satellite_visibility          {_pct(row['any_satellite_visibility'])}  ± {100 * row['vis_std']:.1f}",
        f"local_true_detection_rate         {_pct(row['local_true_detection_rate'])}  ± {100 * row['local_std']:.1f}",
        f"observable_graph_detection_rate   {_pct(row['observable_graph_detection_rate'])}  ± {100 * row['graph_std']:.1f}",
        "",
        "any_satellite_visibility: fraction of target-frames in at least one true FOV.",
        "local_true_detection_rate: memoryless contact on the true target, per agent, given that agent's true FOV.",
        "observable_graph_detection_rate: same conditional rate after fusion and coast.",
        "A non-privileged tip is credit-worthy only inside the configured credit gate and the true FOV.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _ckpt_ok(path: Path) -> bool:
    mark = path / "REVISED.txt"
    return path.is_dir() and (path / "rllib_checkpoint.json").is_file() and mark.is_file() and REVISED_MARK in mark.read_text()


def find_checkpoint(paper_name: str, out: Path, allow_legacy: bool) -> Optional[Path]:
    """Prefer the best revised checkpoint, then the final one, then an explicit legacy opt-in."""
    root = out / "checkpoints" / paper_name
    for sub in ("best", "final"):
        path = root / sub
        if _ckpt_ok(path):
            return path
    if _ckpt_ok(root):
        return root
    legacy = LEGACY_CKPT[paper_name]
    if allow_legacy and legacy.is_dir() and (legacy / "rllib_checkpoint.json").is_file():
        print(
            f"  using legacy checkpoint {legacy} "
            "(trained before the non-privileged coast fix)",
            flush=True,
        )
        return legacy
    if legacy.is_dir():
        print(
            f"  skipping {legacy}: trained before the non-privileged coast fix. "
            "Pass --allow-legacy-checkpoints to load it anyway.",
            flush=True,
        )
    return None


def _register_models():
    from ray.rllib.models import ModelCatalog

    from .models import CommGraphHierModel, FlatMLPModel

    ModelCatalog.register_custom_model("comm_graph_hier", CommGraphHierModel)
    ModelCatalog.register_custom_model("flat_mlp", FlatMLPModel)


def _save_algo(algo, path: Path):
    path = path.resolve()
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    algo.save(str(path))
    (path / "REVISED.txt").write_text(
        REVISED_MARK + "\nTrained by custody_hier.run_paper_results on the non-privileged coast.\n"
    )


def _load_algo(path: Path, internal: str, cfg):
    import json
    import re

    import ray
    from ray.rllib.algorithms.algorithm import Algorithm
    from ray.tune.registry import register_env

    from .train import _env_creator

    path = Path(path).resolve()
    meta_path = path / "rllib_checkpoint.json"
    meta = json.loads(meta_path.read_text())
    state_name = Path(str(meta.get("state_file", "algorithm_state.pkl"))).name
    meta["state_file"] = str(path / state_name)
    meta_path.write_text(json.dumps(meta))
    creator = _env_creator(internal, cfg)
    names = {f"custody_{internal}"}
    blob = (path / state_name).read_bytes()
    names.update(m.decode() for m in re.findall(rb"custody_[A-Za-z0-9_]+", blob))
    for name in names:
        register_env(name, creator)
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    _register_models()
    return Algorithm.from_checkpoint(str(path))


def train_learned(
    paper_name: str,
    cfg,
    seeds: Sequence[int],
    out: Path,
    iters: int,
    num_env_runners: int,
    eval_every: int,
):
    """Train and return (best_algo, final_algo_is_best, best_path, final_path, history)."""
    import ray

    from .train import _mean_return, build_trainer

    internal = INTERNAL[paper_name]
    ray.init(ignore_reinit_error=True, include_dashboard=False)
    _register_models()
    algo = build_trainer(
        internal, cfg,
        num_gpus=0,
        num_env_runners=num_env_runners,
        train_batch_size=4096,
    )
    select = list(seeds[:3])
    best_score = -1.0
    best_iter = 0
    best_path = out / "checkpoints" / paper_name / "best"
    final_path = out / "checkpoints" / paper_name / "final"
    history = []
    print(f"  training {paper_name} for {iters} iterations; selection seeds {select}", flush=True)
    for i in range(1, iters + 1):
        res = algo.train()
        ret = _mean_return(res)
        row = {"iter": i, "return": ret, "selection_custody": float("nan")}
        if i == 1 or i % eval_every == 0 or i == iters:
            met = evaluate_learned(paper_name, algo, cfg, select)
            row["selection_custody"] = met["custody_mean"]
            print(
                f"  {paper_name} iter {i:3d}  return={ret:.1f}  "
                f"selection custody={100 * met['custody_mean']:.1f}%",
                flush=True,
            )
            if met["custody_mean"] > best_score:
                best_score = met["custody_mean"]
                best_iter = i
                _save_algo(algo, best_path)
        else:
            print(f"  {paper_name} iter {i:3d}  return={ret:.1f}", flush=True)
        history.append(row)
    _save_algo(algo, final_path)
    hist_path = out / "checkpoints" / paper_name / "training_history.csv"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["iter", "return", "selection_custody"])
        w.writeheader()
        for row in history:
            w.writerow({
                "iter": row["iter"],
                "return": f"{row['return']:.6f}",
                "selection_custody": f"{row['selection_custody']:.6f}",
            })
    same = (not history) or best_iter == history[-1]["iter"] or best_score < 0
    print(f"  best selection custody {100 * best_score:.1f}% at iter {best_iter}", flush=True)
    return algo, same, best_path, final_path


def learned_rows(cfg, seeds, out: Path, args) -> List[Dict]:
    """One paper row per learned method, plus a final-checkpoint row when it differs.

    The checkpoint is chosen by mean custody on the first three seeds. The
    numbers below are a fresh evaluation on the full seed list.
    """
    rows = []
    for paper_name, _internal in LEARNED:
        print(f"  learned policy {paper_name}", flush=True)
        path = None if args.retrain else find_checkpoint(paper_name, out, args.allow_legacy_checkpoints)
        if path is None:
            final_algo, same, best_path, final_path = train_learned(
                paper_name, cfg, seeds, out,
                iters=args.train_iters,
                num_env_runners=args.num_env_runners,
                eval_every=args.eval_every,
            )
            if same:
                row = evaluate_learned(paper_name, final_algo, cfg, seeds)
                row["checkpoint"] = str(best_path if _ckpt_ok(best_path) else final_path)
                row["role"] = "best"
                rows.append(row)
            else:
                best_algo = _load_algo(best_path, INTERNAL[paper_name], cfg)
                row = evaluate_learned(paper_name, best_algo, cfg, seeds)
                row["checkpoint"] = str(best_path)
                row["role"] = "best"
                rows.append(row)
                final_row = evaluate_learned(paper_name, final_algo, cfg, seeds)
                final_row["checkpoint"] = str(final_path)
                final_row["role"] = "final"
                rows.append(final_row)
        else:
            algo = _load_algo(path, INTERNAL[paper_name], cfg)
            row = evaluate_learned(paper_name, algo, cfg, seeds)
            row["checkpoint"] = str(path)
            row["role"] = path.name if path.name in ("best", "final") else "loaded"
            rows.append(row)
            final_path = path.parent / "final"
            if path.name == "best" and final_path.resolve() != path.resolve() and _ckpt_ok(final_path):
                final_algo = _load_algo(final_path, INTERNAL[paper_name], cfg)
                final_row = evaluate_learned(paper_name, final_algo, cfg, seeds)
                final_row["checkpoint"] = str(final_path)
                final_row["role"] = "final"
                rows.append(final_row)
    return rows


def fp_sweep(cfg, seeds, methods: Sequence[str]) -> List[Dict]:
    rows = []
    for fp in FP_GRID:
        swept = replace(cfg, false_positive_rate=float(fp))
        print(f"  false_positive={fp:g}", flush=True)
        for name in methods:
            row = evaluate_heuristic(name, swept, seeds)
            row["false_positive_rate"] = float(fp)
            rows.append(row)
    return rows


def run_preset(preset: str, cfg, seeds, out: Path, stem: str, make_plots: bool) -> List[Dict]:
    print(f"Heuristics on {preset}", flush=True)
    rows = []
    for paper_name, _key in HEURISTICS:
        rows.append(evaluate_heuristic(paper_name, cfg, seeds))
    by_name = {r["method"]: r for r in rows}
    _write_csv(out / f"{stem}_main_comparison.csv", rows)
    ablation = [by_name[n] for n in ABLATION]
    _write_csv(out / f"{stem}_ablation.csv", ablation)
    print_tables(f"{preset.upper()} main comparison", rows)
    print_tables(f"{preset.upper()} ablation", ablation)
    if make_plots and preset == "hard":
        bar_plot(rows, out / "hard_main.png", "HARD — custody by controller")
        bar_plot(ablation, out / "hard_ablation.png", "HARD — ablation")
        print(f"Wrote {out / 'hard_main.png'} and {out / 'hard_ablation.png'}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description="Revised-paper evaluation for custody_hier")
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 22, 33, 44, 55])
    p.add_argument("--num-sats", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=240)
    p.add_argument("--out", default="results")
    p.add_argument("--medium", action="store_true", help="Also evaluate MEDIUM heuristics")
    p.add_argument(
        "--fp-sweep",
        action="store_true",
        help="Custody vs false-positive rate on HARD (other HARD settings fixed)",
    )
    p.add_argument("--skip-ppo", action="store_true", help="Heuristics only")
    p.add_argument("--retrain", action="store_true", help="Train PPO even if a revised checkpoint exists")
    p.add_argument(
        "--allow-legacy-checkpoints",
        action="store_true",
        help="Load custody_hier_results/ckpts even though those runs predate the coast fix",
    )
    p.add_argument("--train-iters", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--num-env-runners", type=int, default=2)
    args = p.parse_args()
    seeds = tuple(args.seeds)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hard = with_sats(replace(PRESETS["hard"], max_steps=args.max_steps), args.num_sats)

    rows = run_preset("hard", hard, seeds, out, "hard", make_plots=True)
    by_name = {r["method"]: r for r in rows}
    write_ceilings(out / "hard_ceilings.txt", by_name["local_greedy"], seeds, args.max_steps)
    print(f"Wrote {out / 'hard_ceilings.txt'}", flush=True)
    print((out / "hard_ceilings.txt").read_text(), flush=True)

    if args.medium:
        medium = with_sats(replace(MEDIUM, max_steps=args.max_steps), args.num_sats)
        run_preset("medium", medium, seeds, out, "medium", make_plots=False)

    if args.fp_sweep:
        print("False-positive sweep on HARD", flush=True)
        swept = fp_sweep(hard, seeds, [name for name, _key in HEURISTICS])
        _write_csv(out / "hard_fp_sweep.csv", swept, extra_fields=("false_positive_rate",))
        print(f"Wrote {out / 'hard_fp_sweep.csv'}", flush=True)

    train_rows: List[Dict] = []
    if not args.skip_ppo:
        print("Learned policies", flush=True)
        train_rows = learned_rows(hard, seeds, out, args)
        # Main table reports one row per learned method: the best revised checkpoint.
        chosen = []
        for paper_name, _key in LEARNED:
            matches = [r for r in train_rows if r["method"] == paper_name]
            best = next((r for r in matches if r.get("role") == "best"), None)
            chosen.append(best or matches[0])
        main = rows + chosen
        _write_csv(out / "hard_main_comparison.csv", main)
        bar_plot(main, out / "hard_main.png", "HARD — custody by controller")
        print_tables("HARD main comparison, with learned policies", main)
        _write_csv(
            out / "hard_training_summary.csv",
            train_rows,
            extra_fields=("checkpoint", "role"),
        )
        print(f"Wrote {out / 'hard_training_summary.csv'}", flush=True)
    else:
        print("Skipped learned policies (--skip-ppo)", flush=True)

    print(f"Wrote {out / 'hard_main_comparison.csv'} and {out / 'hard_ablation.csv'}", flush=True)


if __name__ == "__main__":
    main()
