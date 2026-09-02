# satellite_RL

Two isolated satellite MARL packages (not SADIE). Different papers, different claims.

| Package | Paper target | Claim |
|---------|--------------|--------|
| `custody_hier/` | MDPI Aerospace / Sensors | Under ISL limits and slot clutter, local MARL sits near the true-detection ceiling; graph fusion + track coast recovers privileged custody. |
| `eosar_tip/` | MDPI Remote Sensing | Under cloud cover, EO-only wastes passes; a cross-sensor EO–SAR policy (heuristic and/or shared PPO) recovers successful collects. |

Do not mix metrics across packages. Heuristic names are never aliases for PPO. Iteration 0 is untrained weights.

## Layout

| Path | Role |
|------|------|
| `custody_hier/` | Range-limited custody + comm-graph PPO |
| `custody_hier_results/` | Custody figures, metrics, checkpoints |
| `eosar_tip/` | Cloud-aware EO–SAR tip-and-cue |
| `eosar_tip_results/` | EO–SAR figures, metrics, PPO checkpoint |
| `baseline/marl_custody_model_new_5.py` | Original shared-policy PPO (unchanged v5.2) |

## Setup

```bash
source /home/dschuster/venv/bin/activate
pip install numpy gymnasium pettingzoo torch "ray[rllib]" matplotlib
cd satellite_RL
```

## Custody (`custody_hier`)

```bash
python -m custody_hier.run_experiments --heuristics-only --num-sats 4 --seeds 11 22 33 44 55
python -m custody_hier.train --method shared_ppo --preset hard --iters 16 --num-gpus 0 --num-env-runners 2
python -m custody_hier.train --method hier_comm  --preset hard --iters 20 --num-gpus 0 --num-env-runners 2
```

HARD (5 seeds): greedy **41.8%**, hier heuristic **90.0%**, privileged **88.6%**. Shared PPO **2.3% → 49.0%**; hier_comm PPO **46.9% → 92.4%**.

## EO–SAR tip-and-cue (`eosar_tip`)

```bash
python -m eosar_tip.smoke --steps 200 --seed 11
python -m eosar_tip.evaluate --seeds 11 22 33 44 55 --steps 300
python -m eosar_tip.run_experiments --seeds 11 22 33 44 55 --steps 300
python -m eosar_tip.train --preset mixed --iters 16 --num-gpus 0 --num-env-runners 2
```

MIXED: EO-greedy **~3.6** successful collects/ep; phenomenology **~33.8**; shared PPO **3.0 untrained → 42.0** (iter 16, seeds 11/22/33). Details in `eosar_tip/README.md`.
