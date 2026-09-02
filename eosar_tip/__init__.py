"""EO–SAR tip-and-cue collection (MDPI Remote Sensing). Isolated from custody_hier."""

from .config import CLEAR, HEAVY, MIXED, PRESETS, EnvConfig, obs_dim
from .env import EOSARTipEnv, make_env

__all__ = [
    "CLEAR",
    "HEAVY",
    "MIXED",
    "PRESETS",
    "EnvConfig",
    "EOSARTipEnv",
    "make_env",
    "obs_dim",
]
