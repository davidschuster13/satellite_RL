# Satellite Custody Model (marl_custody_model_new_5.py)

This document describes the `marl_custody_model_new_5.py` implementation for multi-agent satellite custody coordination using Ray RLlib and Gymnasium.

## Overview

- `marl_custody_model_new_5.py` defines a multi-agent environment `SatelliteCustodyMultiEnv` with 4 satellites and 2 moving targets.
- Agents choose which target to tip or whether to remain passive.
- The environment uses Skyfield to compute satellite positions and target kinematics.
- Training is performed with PPO in Ray RLlib using a shared policy across agents.
- Evaluation measures custody time, handoffs, and per-target coverage.

## Dependencies

The model requires the following packages in the active Python environment:

- `gymnasium`
- `numpy`
- `torch`
- `skyfield`
- `ray`
- `stable-baselines3` (only if you use compatible evaluation code outside Ray)
- `pettingzoo`

Install with pip if needed:

```bash
pip install gymnasium numpy torch skyfield ray pettingzoo
```

## Key files

- `marl_custody_model_new_5.py` — main environment and training script (optimized hyperparameters from tuning)
- `marl_custody_model_new_5.py` (same file) — also contains evaluation helper `evaluate_custody`

## Running training

Use environment variables to control training configuration:

```bash
TRAIN_ITERS=10 NUM_GPUS=0 NUM_ENV_RUNNERS=2 python marl_custody_model_new_5.py
```

Recommended defaults for smaller machines:

```bash
TRAIN_ITERS=20 NUM_GPUS=0 NUM_ENV_RUNNERS=4 python marl_custody_model_new_5.py
```

## Evaluation

The script already includes a rollout evaluation block after training.

To instrument or reproduce evaluation separately, import `SatelliteCustodyMultiEnv` and `evaluate_custody` from the file.

## Publication Metrics and Graphics

Running `python marl_custody_model_new_5.py` now produces:

- `training_metrics.png` — training curves for mean return, custody percentage, handoffs, and final per-target custody
- `training_metrics.csv` — tabular training metrics for iteration, mean return, custody percentage, and handoffs
- `final_rollout_custody.png` — custody fraction over time for the final rollout
- `final_rollout_custody.npy` — numpy array of custody data for further analysis

These outputs are useful for publication figures and quantitative results.

## Plotting Metrics (plot_metrics.py)

To visualize training metrics after a run completes:

```bash
python plot_metrics.py
```

This generates enhanced plots with summary statistics:

```bash
# Plot specific files
python plot_metrics.py --csv training_metrics.csv --rollout final_rollout_custody.npy

# Plot all available metrics
python plot_metrics.py --all
```

## Hyperparameter Tuning

To run automated hyperparameter tuning and compare configurations:

```bash
TRAIN_ITERS=51 NUM_GPUS=0 NUM_ENV_RUNNERS=4 python hyperparameter_tuning.py
```

The tuning script tests these hyperparameter variations:
- **Learning rate** variations: 3e-5, 1e-4 (baseline), 3e-4
- **Entropy coefficient**: 0.001, 0.005 (baseline), 0.02
- **Clip parameter**: 0.05, 0.1 (baseline), 0.2
- **Discount factor (gamma)**: 0.98, 0.99 (baseline), 0.995

Output includes:
- `tuning_results_<timestamp>.csv` — detailed results for all configurations
- `tuning_comparison_<timestamp>.png` — comparative visualization of all configs

The tuning script runs 10 configurations sequentially (adjust grid in `HYPERPARAMETER_GRID` to customize).


## Notes for publication

- The reward design is team- and custody-based, with penalties for loss of visibility and rewards for holding target custody.
- The model uses a shared PPO policy over all satellites to learn coordination patterns.
- The environment uses realistic orbital motion via Skyfield and moving target dynamics.
- **Hyperparameters optimized via systematic tuning**: gamma=0.98 (vs baseline 0.99) for improved long-term planning.

## Troubleshooting

If the script fails at import time, confirm that the active environment is correct and that `ray` and `skyfield` are installed.

```bash
python -c "import skyfield.api, ray, gymnasium"
```

If training is slow, reduce `TRAIN_ITERS` or `NUM_ENV_RUNNERS`, and set `NUM_GPUS=0` on CPU-only systems.
