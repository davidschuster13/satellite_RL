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

The 90% hier figure in `PAPER_DRAFT.md` used the privileged coast and is **not** valid. After the observable-coast fix, rerun:

```bash
python -m custody_hier.evaluate --seeds 11 22 33 44 55
```

That writes `custody_hier_results/controller_comparison.csv`. Greedy and privileged on that rerun match the old HARD numbers (41.8% and 88.6%). The fusion+coast heuristic does not.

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
| `greedy` | Local noisy detections, no memory | Tip nearest blob |
| `local_greedy_with_coast` | Local observable coast, no fusion | Same greedy on coasted slots |
| `coast_only` | Local observable coast, no neighbor messages | Tip the local track, else greedy |
| `fusion_only` | Graph fusion, coast off (`max_coast_age = 0`) | Same tip+Δv controller as hier |
| `hier_heuristic` | Fusion + observable coast | Tip confirmed/coasted track + Δv |
| `privileged` | True FOV geometry | Exclusive nearest visible |
| `shared_ppo` / `ippo` | Local obs, trained PPO | Discrete tip |
| `ppo_fusion` / `ppo_coast` / `ppo_local_coast` | Ablation obs modes, not trained by default | Flat tip |
| `hier_comm` | Graph attention, trained PPO | Assignment + Δv |

HARD controller table (heuristics only):

```bash
python -m custody_hier.evaluate --seeds 11 22 33 44 55
```

## Environment knobs (`custody_hier/config.py`)

- `comm_range_km`, `packet_dropout`
- `sensor_noise_std`, `false_positive_rate`
- Keplerian + J2 (`custody_hier/orbits.py`)
- `fuel_init`, `fuel_dv_cost`
- Presets: `EASY`, `MEDIUM`, `HARD`, `HARD_LINK`
- `HARD_LINK` keeps HARD's constellation and scoring, but coast lasts 1 step, false positives are 0.65, targets move faster, and FOV is 78° so the ~9 800 km neighbor can share a contact. Use it for the ISL-range curve. `HARD` itself is unchanged.

```bash
python -m custody_hier.run_experiments --comm-sweep --seeds 11 22 33 44 55
```

## Original baseline

`python marl_custody_model_new_5.py` is unchanged and remains the legacy
shared-policy PPO custody trainer.
