# satellite_RL

Communication-aware hierarchical multi-agent RL for persistent satellite custody.
Package for an MDPI Aerospace / Sensors paper. Isolated from SADIE.

**Title:** Communication-Aware Hierarchical Multi-Agent Reinforcement Learning for Robust Satellite Custody under Realistic Constraints

**Claim:** Under range-limited ISL, packet dropout, and slot-level false positives, memoryless local policies (greedy or shared-policy PPO) stay near the local true-detection ceiling (~42–49% on HARD). A graph-conditioned controller that fuses agreeing neighbor contacts and coasts the last confirmed track recovers the visibility/privileged ceiling (~90–92%).

## Layout

| Path | Role |
|------|------|
| `custody_hier/` | PettingZoo env, graph-attention PPO, heuristics, plots |
| `custody_hier_results/` | 5-seed metrics, paper figures, PPO training CSVs + checkpoints |
| `baseline/marl_custody_model_new_5.py` | Original shared-policy PPO (unchanged v5.2) |
| `custody_hier/PAPER_DRAFT.md` | Honest numbers for the manuscript |

## Setup

```bash
source /home/dschuster/venv/bin/activate   # or your own env
pip install numpy gymnasium pettingzoo torch "ray[rllib]" matplotlib
cd satellite_RL
```

## Reproduce

Heuristic tables and sweep figures (not PPO):

```bash
python -m custody_hier.run_experiments --heuristics-only --num-sats 4 --seeds 11 22 33 44 55
```

HARD (5 seeds): greedy **41.8%**, hier heuristic **90.0%**, privileged **88.6%**.

Train PPO:

```bash
python -m custody_hier.train --method shared_ppo --preset hard --iters 16 --num-gpus 0 --num-env-runners 2
python -m custody_hier.train --method hier_comm  --preset hard --iters 20 --num-gpus 0 --num-env-runners 2
```

Measured on HARD: shared PPO **2.3% → 49.0%** (iter 16); hier_comm PPO **46.9% → 92.4%** (iter 20). Iteration 0 is untrained weights. Do not use older 93% copy-task logs.

See `custody_hier/README.md` for method names (heuristics vs RLlib are never mixed).
