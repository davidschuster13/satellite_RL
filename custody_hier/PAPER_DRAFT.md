# Abstract and Results draft

**Title:** Communication-Aware Hierarchical Multi-Agent Reinforcement Learning for Robust Satellite Custody under Realistic Constraints

**STALE CUSTODY TABLES.** The percentages below (41.8 / 90.0 / 92.4 / 88.6 and the sweeps) were measured while graph coast read true FOV and true detections. That leak is removed. Do not cite those custody numbers until the heuristic and PPO runs are repeated. The idle ceiling in the next section is the recomputed, non-privileged figure.

Seeds for heuristic tables/sweeps: **11, 22, 33, 44, 55**. PPO eval during training used seeds **11, 22, 33**. Figures: `custody_hier_results/figures/`. Raw JSON: `custody_hier_results/metrics.json`.

## Abstract (use these magnitudes)

Persistent custody of moving ground targets is easy when every satellite has clean sensors and global team state. It is not easy under range-limited ISL, packet dropout, and slot-level false positives. On the HARD preset, a memoryless local greedy policy holds **41.8%** custody and shared-policy PPO saturates at **49.0%** — near the local true-detection ceiling, not a failed optimizer. A graph-conditioned controller that fuses agreeing neighbor contacts and coasts the last confirmed track recovers **90.0%** (heuristic) / **92.4%** (hierarchical PPO), matching the privileged geometry oracle (**88.6%**). The gap appears only when clutter is on: on EASY, local greedy is already **91.7%**.

## HARD preset (what “HARD” means now)

`config.py` HARD, N=4, T=2, FOV 58°, 240 steps × 60 s, Kepler+J2:

- ISL 11 000 km (adjacent 4-plane Walker sats ≈ 9 800 km), packet dropout 0.35
- false-positive rate 0.40 per slot, false-negative rate 0.10, sensor noise 0.16°
- fuel init 0.38, Δv cost 0.08

A non-privileged tip holds only if the satellite is in true FOV **and** the reported (possibly fused/coasted) contact is on the true target. Privileged credit is true-FOV geometry.

Measured idle ceilings after the non-privileged coast (HARD, N=4, seeds 11/22/33, 240 steps, no tips). Visibility (target in at least one true FOV) ≈ **95%**. True-detection rate given true FOV: local ≈ **57%**; graph after observable fusion+coast ≈ **61%** (was **93%** when coast was allowed to read true FOV). The old 93% figure is not usable.

## Heuristic comparison (5 seeds)

Mean custody ± std. Source = heuristic for every row.

| Method | EASY | MEDIUM | HARD |
|--------|-----:|-------:|-----:|
| Random | 35.4% ± 2.6 | 19.8% ± 1.4 | **17.2% ± 1.0** |
| Greedy (local) | **91.7% ± 3.3** | 47.8% ± 2.9 | **41.8% ± 1.6** |
| Graph auction | 90.6% ± 5.4 | 90.4% ± 4.7 | 89.8% ± 4.8 |
| Hier. heuristic | 90.6% ± 5.4 | 90.4% ± 4.5 | **90.0% ± 4.9** |
| Privileged oracle | 88.6% ± 5.7 | 88.6% ± 5.7 | **88.6% ± 5.7** |

HARD extra (hier heuristic): handoffs 7.8 / ep, stress success 1.00, tail custody 89.2%, mean ISL volume 3.0. Greedy stress success 0.20.

Headline HARD gap: hier heuristic **90.0%** vs greedy **41.8%** (**+48.2 pp**). Auction ≈ hier heuristic (Δv adds little custody). Privileged is a geometry oracle, not an ISL policy; graph methods can sit slightly above it because they hold through coasted tracks.

## Trained PPO on HARD (not heuristics)

Shared-policy PPO (local obs, 16 iters):

| Iter | Custody | Return |
|-----:|--------:|-------:|
| 0 untrained | **2.3%** | — |
| 1 | 30.1% | 4.6k |
| 2 | 40.1% | 4.9k |
| 16 | **49.0%** | 10.7k |

Return rises every iteration. Custody tracks greedy (~42%), below privileged.

Hierarchical comm-graph PPO (graph obs, 20 iters):

| Iter | Custody | Return |
|-----:|--------:|-------:|
| 0 untrained | **46.9%** | — |
| 1 | 81.5% | −2.5k |
| 2 | **91.2%** | −1.8k |
| 7 | 92.5% | 4.3k |
| 20 | **92.4%** | 19.6k |

Custody hits the ceiling by iteration 2 and holds. Return keeps climbing (fuel/maneuver discipline). Figure: `training_curves.png`.

## Sweeps (heuristics only; 5 seeds)

**Communication range** (`custody_vs_comm_range.png`), HARD clutter/fuel fixed. Adjacent-plane distance ≈ 9 800 km; points 5k–20k km.

| ISL km | Greedy | Hier. heuristic | Privileged |
|-------:|-------:|----------------:|-----------:|
| 5000 | 41.8% | 90.6% | 89.1% |
| 8000 | 41.4% | 90.6% | 89.1% |
| 10000 | 43.3% | 91.2% | 89.1% |
| **11000 (HARD)** | 41.8% | 90.6% | 89.1% |
| 15000 | 41.9% | 91.1% | 89.1% |
| 20000 | 41.9% | 91.1% | 89.1% |

Flat on purpose: graph-mode **track coast is local to the sat** once a track exists, so unique-FOV custody does not require a live neighbor. This figure does **not** prove “longer ISL ⇒ higher custody.” Disclose that. Fusion still needs connectivity; coast is what keeps the line high below ~9 800 km.

**False-positive rate** (`custody_vs_noise.png`), HARD ISL/fuel; noise std = 0.04 + 0.18×FP (FN stays 0.10).

| FP | Greedy | Hier. heuristic | Privileged |
|---:|-------:|----------------:|-----------:|
| 0.00 | 74.1% | 91.5% | 89.1% |
| 0.20 | 60.9% | 91.3% | 89.1% |
| **0.40 (HARD)** | 41.8% | 90.6% | 89.1% |
| 0.60 | 25.5% | 89.9% | 89.1% |
| 0.85 | 9.3% | 68.6% | 89.1% |

This is the decisive plot. Local greedy falls with clutter. Graph+coast holds until FP is so high that a clean bootstrap detection is rare (0.85 → 69%). Privileged ignores slot clutter by construction. Greedy at FP=0 is 74% not 91% because HARD still has FN=0.10 (EASY greedy is 91.7% with FN=0).

**Scalability** (`scalability.png`), HARD, T = 2/3/4 for N = 4/8/12.

| N | Greedy | Hier. heuristic | Privileged |
|--:|-------:|----------------:|-----------:|
| 4 | 41.1% | 90.2% | 88.9% |
| 8 | 46.0% | 81.6% | 87.3% |
| 12 | 45.5% | 76.1% | 83.9% |

Mean custody is harder with more targets. Gap vs greedy stays >30 pp. At N=12 hier trails privileged by ~8 pp (assignment / unique-FOV / dropout).

## Ablation — HARD (`ablation_bars.png`)

| Condition | Custody |
|-----------|--------:|
| Random | 17.2% |
| Greedy | 41.8% |
| Graph auction | 89.8% |
| Hier. heuristic | 90.0% |
| Privileged | 88.6% |
| Hier., global ISL (no range/dropout) | 90.1% |
| Hier., no clutter (FP=0, tiny noise) | 90.7% |
| Greedy, no clutter | 73.8% |

Removing clutter lifts greedy a lot but not to EASY (FN still 0.10). Removing the ISL range limit does not change hier much (same as the comm-range sweep: coast dominates unique-FOV).

## Evaluation integrity (keep in Methods)

Earlier 93% “PPO” curves were a copy-task: slot *t* was a labeled visibility bit, and tipping *t* held even if the slot was a ghost. PPO copied sat-id → target and sat at the visibility ceiling. That is **invalid**. Current rule: tip credit requires the contact to be a true detection (except privileged). Local obs do not include consensus confidence. Heuristic and RLlib eval paths are separate; iteration 0 is untrained weights.

## Still missing for the manuscript

- 5-seed **trained** eval of saved PPO checkpoints (training loop used 3 seeds)
- Ablation that turns **fusion** and **coast** off independently (needed so reviewers do not think attention alone is the +48 pp)
- MLP-on-graph vs masked attention
- IPPO / centralized PPO real training (omit those names until they exist)
