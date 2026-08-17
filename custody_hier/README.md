# Communication-Aware Hierarchical MARL for Satellite Custody

Isolated package for the MDPI Aerospace / Sensors paper. It does **not** modify
`marl_custody_model_new_5.py` (flat shared-policy baseline, kept as-is) and does
not touch any SADIE code.

**Title:** Communication-Aware Hierarchical Multi-Agent Reinforcement Learning
for Robust Satellite Custody under Realistic Constraints

**Claim:** Under range-limited communication, sensor noise, and fuel limits,
flat shared-policy MARL degrades sharply; a hierarchical communication-graph
controller maintains high custody.

## Setup

From `~/python` (this workspace):

```bash
source /home/dschuster/venv/bin/activate
```

Needs: `numpy`, `gymnasium`, `pettingzoo`, `torch`, `ray[rllib]`, `matplotlib`.

## What is actually trained vs heuristic

Earlier figures labeled `ippo` / `shared_ppo` / `hier_comm` as RL while evaluating
**hand-coded greedy/auction**. That made training curves look flat and RL numbers
identical to non-RL. That aliasing is removed.

| Name | What it is |
|------|------------|
| `random`, `greedy`, `auction`, `hier_heuristic`, `privileged` | Heuristics only |
| `shared_ppo`, `ippo`, `centralized_ppo`, `hier_comm` | RLlib PPO; iter 0 is **untrained weights** |

## Heuristic gap check

```bash
cd /home/dschuster/python
source /home/dschuster/venv/bin/activate
python -m custody_hier.run_experiments --heuristics-only --num-sats 4 --seeds 11 22 33 44 55
```

HARD (5 seeds, current env): greedy **41.8%**, hier_heuristic **90.0%**, privileged **88.6%**. These are **not** PPO. Figures land in `custody_hier_results/figures/`. Numbers: `PAPER_DRAFT.md` and `metrics.json`.

## Train real PPO (required for training_curves.png)

```bash
python -m custody_hier.train --method shared_ppo --preset hard --iters 16 --num-gpus 0 --num-env-runners 2
python -m custody_hier.train --method hier_comm  --preset hard --iters 16 --num-gpus 0 --num-env-runners 2
```

Or both, plus heuristic sweeps:

```bash
python -m custody_hier.run_experiments --train-iters 16 --num-gpus 0 --num-env-runners 2
```

Logs must show `iter 0 UNTRAINED source=rllib` well below the heuristic, then
rising custody **and** episode return. Checkpoints and CSVs:

- `custody_hier_results/ckpts/shared_ppo/training_history.csv`
- `custody_hier_results/ckpts/hier_comm/training_history.csv`
- `custody_hier_results/figures/training_curves.png`

Measured on HARD: **shared PPO** untrained 2.3% → **49.0%** at iter 16 (near greedy 42%).
**hier_comm PPO** untrained 46.9% → **91% by iter 2**, **92.4%** at iter 20 (privileged ~89%).
The 42% HARD collapse is the **local** policy class, not “PPO cannot learn.”
Do not use older 93% copy-task logs.

## Methods

| Name | Information | Action |
|------|-------------|--------|
| `greedy` | Local noisy detections + ghosts | Tip nearest blob (heuristic) |
| `shared_ppo` / `ippo` | Local obs, trained PPO | Discrete tip |
| `auction` / `hier_heuristic` | ISL graph | Confirmed-detection assignment (heuristic) |
| `centralized_ppo` | Privileged obs, trained PPO | Discrete tip |
| `hier_comm` | Graph attention, trained PPO | Assignment + Δv |

## Environment knobs (`custody_hier/config.py`)

- `comm_range_km`, `packet_dropout`
- `sensor_noise_std`, `false_positive_rate`
- Keplerian + J2 (`custody_hier/orbits.py`)
- `fuel_init`, `fuel_dv_cost`
- Presets: `EASY`, `MEDIUM`, `HARD`

## Original baseline

`python marl_custody_model_new_5.py` is unchanged and remains the legacy
shared-policy PPO custody trainer.
