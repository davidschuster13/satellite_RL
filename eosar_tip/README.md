# EO–SAR tip-and-cue (MDPI Remote Sensing)

Isolated package. **Not** a follow-on to `custody_hier` (ISL clutter / identity custody).
The claim here is cloud-aware optical vs SAR collection and cross-sensor tip-and-cue.

## Layout

| File | Status |
|------|--------|
| `config.py` | Phase 1 — CLEAR / MIXED / HEAVY |
| `clouds.py` | Phase 1 — advecting correlated opacity field |
| `orbits.py` | Phase 1 — circular Keplerian access |
| `env.py` | Phase 1 — PettingZoo ParallelEnv |
| `smoke.py` | Phase 1 — random + forced-collect physics check |
| `policies.py` | Phase 2 — heuristics only |
| `evaluate.py` | Phase 2 — `evaluate_method` (heuristics); `evaluate_algo` is Phase 4 |
| `plot.py` | Phase 3 — publication figures (Agg) |
| `run_experiments.py` | Phase 3 — heuristic sweeps + `eosar_tip_results/` |
| `train.py` | Phase 4 — shared PPO, iter 0 untrained |

Default constellation: **3 EO + 2 SAR**, 3 fixed AOIs, 60 s × 300 steps.

## Actions (discrete)

`0` idle · `1..K` collect site k · `K+1..2K` tip partner sensor for site k.

EO collect succeeds only if site opacity `< cloud_threshold`. SAR succeeds in weather
(mild quality degradation). Tips are short-lived partner cues, not privileged cloud.

## Smoke (Phase 1)

```bash
source /home/dschuster/venv/bin/activate
cd /home/dschuster/python
python -m eosar_tip.smoke --steps 200 --seed 11
```

Expect: CLEAR EO succeeds often; HEAVY EO fails on cloud; HEAVY SAR still succeeds
when in access. Random-policy collect rates are **not** paper numbers.

## Heuristic table (Phase 2)

```bash
python -m eosar_tip.evaluate --seeds 11 22 33 44 55 --steps 300
```

Names `random`, `eo_greedy`, `sar_greedy`, `phenomenology_heuristic`, `privileged_oracle`
are heuristics. `shared_ppo` is rejected here.

## Train shared PPO (Phase 4)

```bash
python -m eosar_tip.train --preset mixed --iters 16 --num-gpus 0 --num-env-runners 2
```

Iter 0 is **untrained weights** (`source=rllib`). Writes
`eosar_tip_results/figs/training_curves.png` and
`eosar_tip_results/ckpts/shared_ppo/training_history.csv`.

## Figures (Phase 3)

```bash
python -m eosar_tip.run_experiments --seeds 11 22 33 44 55 --steps 300
```

Writes `eosar_tip_results/figs/` (`preset_comparison`, `cloud_sensitivity`, `ablation`,
`example_rollout`) plus `metrics.json` and CSVs. No PPO in these figures.

## Presets

- **CLEAR** — low cloud; EO-only should be strong.
- **MIXED** — partial cloud; tip-and-cue should win (Phase 2+).
- **HEAVY** — high cloud; SAR-heavy should dominate.
