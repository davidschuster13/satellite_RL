"""Experiment and environment configuration.

Original marl_custody_model_new_5.py is left untouched; this package is the
communication-aware hierarchical paper code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional, Sequence


MAX_SATS = 12
MAX_TARGETS = 4
MAX_NEIGHBORS = 6
# neighbor message: fuel + assignment one-hot (MAX_TARGETS+1) + per-target (dlat, dlon, conf)
MSG_DIM = 1 + (MAX_TARGETS + 1) + MAX_TARGETS * 3  # 18

FEATURES_PER_TARGET = 8  # dlat, dlon, dist, visible, conf, snr, my_hold, held_local


def obs_dim() -> int:
    # one-hot id + fuel,power,degree,assigned_oh + targets + neighbor msgs + mask
    return (
        MAX_SATS
        + 3
        + (MAX_TARGETS + 1)
        + MAX_TARGETS * FEATURES_PER_TARGET
        + MAX_NEIGHBORS * MSG_DIM
        + MAX_NEIGHBORS
    )


@dataclass
class EnvConfig:
    num_sats: int = 4
    num_targets: int = 2
    max_steps: int = 240
    dt_sec: float = 60.0
    altitude_km: float = 550.0
    inclination_deg: float = 45.0
    fov_deg: float = 58.0
    comm_range_km: float = 3500.0
    packet_dropout: float = 0.05
    sensor_noise_std: float = 0.04  # degrees
    false_positive_rate: float = 0.15
    false_negative_rate: float = 0.0
    ghost_lifetime: int = 6
    # Dimensionless tank fraction. 1.0 is a full tank. Each accepted Δv burns
    # fuel_dv_cost of that tank and applies dv_mps meters/second in RTN.
    fuel_init: float = 1.0
    fuel_dv_cost: float = 0.045
    dv_mps: float = 2.0
    # Hierarchical heuristic maneuvers only while fuel exceeds this multiple of fuel_dv_cost.
    hier_fuel_margin: float = 1.5
    power_init: float = 1.0
    power_tip_cost: float = 0.004
    power_regen: float = 0.003
    power_tip_min: float = 0.05  # a tip is issued only while power is strictly above this
    # Fusion: contacts within cluster_deg form a cluster. The cluster is
    # adopted only when it contains at least fusion_min_count reports.
    cluster_deg: float = 4.0
    fusion_min_count: int = 2
    neighbor_conf_per_agree: float = 0.5  # added per agreeing ISL neighbor, clipped to 1
    persist_deg: float = 3.5  # lower bound of the observable coast consistency ball
    # Coast is non-privileged: age limit and the 1.5× sensor-noise consistency ball.
    max_coast_age: int = 4  # steps to keep last confirmed pointing (3–5)
    coast_consistency_mult: float = 1.5  # × sensor_noise_std
    coast_conf_min: float = 0.45  # neighbor-agreement / fused-contact threshold
    # Credit gate for a non-privileged tip. Not an input to coast or fusion.
    # gate = max(floor, noise_mult * sensor_noise_std + noise_bias).
    credit_hit_floor_deg: float = 5.0
    credit_hit_noise_mult: float = 3.0
    credit_hit_noise_bias_deg: float = 2.0
    # Reward terms. Local terms hit one satellite; team terms are added to every agent.
    reward_sustain: float = 6.0  # holder re-tips a credit-worthy contact in true FOV
    reward_bad_tip: float = -7.0  # holder in FOV, tip not credit-worthy; custody drops
    reward_lost_fov: float = -10.0  # holder leaves true FOV; custody drops
    reward_acquire: float = 14.0  # uncovered target taken by a credit-worthy tip
    reward_clutter: float = -3.0  # active tip whose contact fails the credit gate
    reward_per_held: float = 10.0  # team, per target currently held
    reward_all_held: float = 14.0  # team, every target held
    reward_gain: float = 8.0  # team, per target newly acquired this step
    reward_maneuver: float = -4.0  # team, per satellite that commands a nonzero Δv
    inplane_sep_deg: float = 25.0  # pair spacing when N>=8
    # Constant-velocity targets. Speed is the half-width of Uniform, deg/step,
    # drawn once at reset (not a new step each frame).
    target_speed_lat: float = 0.02
    target_speed_lon: float = 0.10
    target_lat_limit_deg: float = 50.0
    target_spawn_band_deg: float = 42.0
    target_spawn_lat_deg: float = 4.0
    target_spawn_lon_deg: float = 8.0
    seed: int = 0

    def targets_for_sats(self) -> int:
        return {4: 2, 8: 3, 12: 4}.get(self.num_sats, max(2, self.num_sats // 3))


EASY = EnvConfig(
    comm_range_km=2.0e4,
    packet_dropout=0.0,
    sensor_noise_std=0.01,
    false_positive_rate=0.0,
    fuel_init=1.0,
    fuel_dv_cost=0.02,
)

MEDIUM = EnvConfig(
    comm_range_km=11000.0,
    packet_dropout=0.12,
    sensor_noise_std=0.08,
    false_positive_rate=0.35,
    false_negative_rate=0.08,
    fuel_init=0.70,
    fuel_dv_cost=0.05,
)

# Hard: intermittent ISL (adjacent planes ~9800 km), clutter overwrites
# the *labeled* target slots so "copy vis bit → tip" is no longer optimal.
HARD = EnvConfig(
    comm_range_km=11000.0,
    packet_dropout=0.35,
    sensor_noise_std=0.16,
    false_positive_rate=0.40,
    false_negative_rate=0.10,
    ghost_lifetime=8,
    fuel_init=0.38,
    fuel_dv_cost=0.08,
)

# Communication-sensitive variant of HARD. Original HARD is unchanged.
# Adjacent planes are ~9 800 km and 90° apart. HARD's 58° FOV almost never
# co-covers a target, so a range sweep cannot matter. HARD_LINK widens FOV
# so that neighbor can share a contact. Coast lasts one step, slot clutter
# is heavy, targets move faster, and packet loss is low enough that ISL
# range (not dropout) is the knob. A neighbor contact that matches the
# track can refresh it; without that link the track dies on the next ghost.
HARD_LINK = replace(
    HARD,
    max_coast_age=1,
    false_positive_rate=0.65,
    false_negative_rate=0.10,
    packet_dropout=0.05,
    fov_deg=78.0,
    target_speed_lat=0.05,
    target_speed_lon=0.25,
)


def with_sats(cfg: EnvConfig, num_sats: int) -> EnvConfig:
    out = replace(cfg, num_sats=num_sats)
    out.num_targets = out.targets_for_sats()
    return out


PRESETS: Dict[str, EnvConfig] = {
    "easy": EASY,
    "medium": MEDIUM,
    "hard": HARD,
    "hard_link": HARD_LINK,
}


@dataclass
class PPOHyperParams:
    """PPO settings used by custody_hier.train.build_trainer.

    train_batch_size is RLlib's old-API timestep count: one iteration samples
    this many environment steps, then runs num_sgd_iter passes over minibatches.
    """

    train_batch_size: int = 4096
    minibatch_size: int = 1024
    num_sgd_iter: int = 8
    lr: float = 3e-4
    gamma: float = 0.99
    lambda_: float = 0.95
    entropy_coeff: float = 0.02
    clip_param: float = 0.2
    vf_clip_param: float = 20.0
    vf_share_layers: bool = True
    hidden_size: int = 128
    activation: str = "tanh"
    num_env_runners: int = 2
    num_gpus: int = 0
    attn_mask_fill: float = -1.0e9

    def effective_minibatch(self) -> int:
        return min(int(self.minibatch_size), int(self.train_batch_size))


def credit_gate_deg(cfg: EnvConfig) -> float:
    """Angular acceptance radius for a non-privileged custody credit, in degrees."""
    return max(
        float(cfg.credit_hit_floor_deg),
        float(cfg.credit_hit_noise_mult) * float(cfg.sensor_noise_std) + float(cfg.credit_hit_noise_bias_deg),
    )


def coast_gate_deg(cfg: EnvConfig) -> float:
    """Observable coast consistency ball, in degrees. Does not use the credit gate."""
    return max(
        float(cfg.coast_consistency_mult) * float(cfg.sensor_noise_std),
        float(cfg.persist_deg),
    )


def format_experiment_config(
    cfg: EnvConfig,
    *,
    preset: str = "",
    ppo: Optional[PPOHyperParams] = None,
    method: str = "hier_comm",
    eval_seeds: Optional[Sequence[int]] = None,
) -> str:
    """Return a paper-ready dump of the experiment settings.

    Copy the returned text into the paper. Values are the ones the code will
    run, including gates that are computed from the raw fields.
    """
    hp = ppo or PPOHyperParams()
    seeds = list(eval_seeds) if eval_seeds is not None else [11, 22, 33, 44, 55]
    self_dim = MAX_SATS + 3 + (MAX_TARGETS + 1) + MAX_TARGETS * FEATURES_PER_TARGET
    name = preset or "(custom EnvConfig)"
    credit = credit_gate_deg(cfg)
    coast = coast_gate_deg(cfg)
    lines = [
        f"Experiment config — preset {name}",
        "",
        "Constellation and episode",
        f"  satellites N = {cfg.num_sats}, targets = {cfg.num_targets}",
        f"  episode length = {cfg.max_steps} steps, dt = {cfg.dt_sec:g} s",
        f"  altitude = {cfg.altitude_km:g} km, inclination = {cfg.inclination_deg:g} deg",
        f"  FOV = {cfg.fov_deg:g} deg, in-plane pair spacing (N>=8) = {cfg.inplane_sep_deg:g} deg",
        f"  ISL range = {cfg.comm_range_km:g} km, packet dropout = {cfg.packet_dropout:g}",
        f"  evaluation seeds = {seeds}",
        "",
        "Sensors",
        f"  noise std = {cfg.sensor_noise_std:g} deg",
        f"  false positive = {cfg.false_positive_rate:g}, false negative = {cfg.false_negative_rate:g}",
        "",
        "Fusion",
        f"  clustering radius = {cfg.cluster_deg:g} deg",
        f"  minimum agreement count = {cfg.fusion_min_count} reported contacts",
        f"  neighbor confidence per agreeing contact = {cfg.neighbor_conf_per_agree:g} (clipped to 1)",
        f"  high-confidence threshold = {cfg.coast_conf_min:g}",
        "  A component adopts the mean of the largest in-radius cluster on a slot",
        "  only when that cluster has at least the minimum agreement count.",
        "  A satellite adopts it when it reported the slot or a direct neighbor is in the cluster.",
        "",
        "Coast (non-privileged)",
        f"  MAX_COAST_AGE = {cfg.max_coast_age} step" + ("s" if int(cfg.max_coast_age) != 1 else ""),
        f"  consistency multiplier = {cfg.coast_consistency_mult:g} × sensor noise",
        f"  persist lower bound = {cfg.persist_deg:g} deg",
        f"  operative consistency gate = {coast:.4g} deg",
        "  Gate = max(multiplier × sensor noise, persist lower bound).",
        "  The coast rule does not read true FOV, true detection, or the credit gate.",
        "",
        "Credit / tip acceptance",
        f"  floor = {cfg.credit_hit_floor_deg:g} deg",
        f"  noise term = {cfg.credit_hit_noise_mult:g} × sensor noise + {cfg.credit_hit_noise_bias_deg:g} deg",
        f"  operative credit gate = {credit:.4g} deg",
        "  A non-privileged tip holds custody only if the target is in true FOV and the",
        "  reported contact (after fusion and coast) is inside this gate of the true target.",
        "  Privileged credit uses true FOV only.",
        "",
        "Fuel and power",
        "  Fuel unit: dimensionless tank fraction (1 = full tank), not kilograms.",
        f"  initial fuel = {cfg.fuel_init:g}",
        f"  Δv cost = {cfg.fuel_dv_cost:g} tank fraction per accepted maneuver",
        f"  Δv magnitude = {cfg.dv_mps:g} m/s in the RTN frame (prograde, retrograde, +normal, -normal)",
        "  A Δv command is rejected when remaining fuel is below the Δv cost.",
        f"  Hierarchical heuristic maneuvers only while fuel > {cfg.hier_fuel_margin:g} × Δv cost.",
        f"  initial power = {cfg.power_init:g} (dimensionless)",
        f"  tip power cost = {cfg.power_tip_cost:g}, regen per step = {cfg.power_regen:g}",
        f"  a tip is issued only while power > {cfg.power_tip_min:g}",
        "",
        "Target motion",
        "  Constant velocity, sampled once at episode start.",
        f"  lat rate ~ Uniform[-{cfg.target_speed_lat:g}, {cfg.target_speed_lat:g}] deg/step",
        f"  lon rate ~ Uniform[-{cfg.target_speed_lon:g}, {cfg.target_speed_lon:g}] deg/step",
        f"  latitude clipped to ±{cfg.target_lat_limit_deg:g} deg; longitude wrapped to [-180, 180]",
        "  Spawn: target t at satellite (t mod N) subpoint, plus",
        f"  Uniform[-{cfg.target_spawn_lat_deg:g}, {cfg.target_spawn_lat_deg:g}] deg lat and",
        f"  Uniform[-{cfg.target_spawn_lon_deg:g}, {cfg.target_spawn_lon_deg:g}] deg lon,",
        f"  with spawn latitude clipped to ±{cfg.target_spawn_band_deg:g} deg.",
        "",
        "Reward (added every step)",
        f"  local +{cfg.reward_sustain:g}  holder re-tips a credit-worthy contact while the target is in true FOV",
        f"  local {cfg.reward_bad_tip:g}  holder is in true FOV but the tip is not credit-worthy; custody drops",
        f"  local {cfg.reward_lost_fov:g}  holder leaves true FOV; custody drops",
        f"  local +{cfg.reward_acquire:g}  a free satellite acquires an uncovered target with a credit-worthy tip",
        f"  local {cfg.reward_clutter:g}  active tip whose reported contact is outside the credit gate",
        f"  team +{cfg.reward_per_held:g} × (targets held)",
        f"  team +{cfg.reward_all_held:g}  when every target is held",
        f"  team +{cfg.reward_gain:g} × (targets newly acquired this step)",
        f"  team {cfg.reward_maneuver:g} × (satellites that command a nonzero Δv)",
        "  Each agent's reward is the team sum plus its own local terms.",
        "",
        f"PPO ({method})",
        f"  steps per iteration (train_batch_size) = {hp.train_batch_size}",
        f"  minibatch size = {hp.effective_minibatch()} (configured {hp.minibatch_size})",
        f"  SGD epochs per iteration = {hp.num_sgd_iter}",
        f"  learning rate = {hp.lr:g}, gamma = {hp.gamma:g}, GAE lambda = {hp.lambda_:g}",
        f"  clip = {hp.clip_param:g}, value clip = {hp.vf_clip_param:g}, entropy coeff = {hp.entropy_coeff:g}",
        f"  env runners = {hp.num_env_runners}, GPUs = {hp.num_gpus}",
        f"  hidden size = {hp.hidden_size}, activation = {hp.activation}, value head shares the trunk = {hp.vf_share_layers}",
        f"  hier_comm uses CommGraphHierModel and MultiDiscrete tip + Δv.",
        "  shared_ppo, ippo, centralized_ppo, and the ablation PPO aliases use FlatMLPModel",
        "  (neighbor block ignored) and a flat tip action.",
        f"  Self encoder input dim = {self_dim}. Message dim = {MSG_DIM}. Neighbor slots = {MAX_NEIGHBORS}.",
        "  Graph net: Linear(self → hid) + tanh; Linear(message → hid) + tanh;",
        "  attention score Linear(hid → 1); fuse Linear(2·hid → hid) + tanh + Linear(hid → hid) + tanh;",
        "  policy Linear(hid → actions); value Linear(hid → 1).",
        "  Flat net: Linear(self → hid) + tanh + Linear(hid → hid) + tanh, then the same heads.",
        "  Attention mask: a neighbor slot is live when its mask bit is +1 and empty when it is -1.",
        f"  Empty-slot logits are filled with {hp.attn_mask_fill:g} before softmax.",
        "  If every slot is empty, attention weights are set to 0 and the context vector is 0.",
        "",
    ]
    return "\n".join(lines)


def print_experiment_config(*args, **kwargs) -> str:
    """Print format_experiment_config and return the same text."""
    text = format_experiment_config(*args, **kwargs)
    print(text)
    return text


def _config_main():
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description="Print the paper experiment-config summary")
    p.add_argument("--preset", default="hard", choices=sorted(PRESETS))
    p.add_argument("--num-sats", type=int, default=4)
    p.add_argument("--method", default="hier_comm")
    p.add_argument("--seeds", type=int, nargs="*", default=[11, 22, 33, 44, 55])
    p.add_argument("--out", default="", help="Optional path to also write the summary")
    args = p.parse_args()
    cfg = with_sats(PRESETS[args.preset], args.num_sats)
    text = print_experiment_config(cfg, preset=args.preset, method=args.method, eval_seeds=args.seeds)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path}")


if __name__ == "__main__":
    _config_main()
