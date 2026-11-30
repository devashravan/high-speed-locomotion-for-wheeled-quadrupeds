"""rl_ownfast stage r5 (30 Nov 2026): the r3 env plus the per-env actuator delay passed to the trainer.

r5t (mid-speed tracking, rl/r5_bc.py) calibrates its teacher command per delay, so the env writes the episode's delay
(physics steps, set by the B1 reset event) to ``extras["r5_lag"]`` every policy step. Nothing else changes; the actor
does not observe the delay. r5p (peak speed) reuses the r4s trainer on this env unchanged.
"""

from __future__ import annotations

import torch
from mjlab.managers import TerminationTermCfg

from . import phase4_r3_env_cfg as r3


def _r5_lag_term(env):
    """Every policy step (before the reset): extras["r5_lag"] [N] = this episode's delay in physics steps."""
    lag = getattr(env, "_xt_b1_lag", None)
    env.extras["r5_lag"] = (torch.full((env.num_envs,), -1.0, device=env.device) if lag is None else lag.float())
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def r5_env_cfg(play: bool = False):
    cfg = r3.r3_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["r5_lag"] = TerminationTermCfg(func=_r5_lag_term)
    return cfg


def r5t_runner_cfg():
    cfg = r3.r3_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r5_bc:R5BCPPO"
    cfg.run_name = "r5t"
    return cfg
