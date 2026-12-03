"""Plan 39 W1 (3 Dec 2026): m22 @5342 on the organisers' 33-35 rad/s wheel.

m22's own task (phase4_m22_env_cfg.arm21d2_env_cfg, its env vars set by scripts/rl_ownfast/w33.env) plus the
``wheel_plant`` reset event: each robot draws a wheel free-spin speed W and a split between extra damping and a weaker
motor (mdp/domain_randomization.py). The W band ramps from 40 to [33, 35] over XT_W33_RAMP iterations, then holds;
XT_W33_HEDGE of the robots keep W in (35, 40]. The copy loss is m22's (rl/joint_bc_m22.py) with the W33 options.
Network, actor obs, actions and deploy contract unchanged.
"""

from __future__ import annotations

import os

import dataclasses

import torch
from mjlab.managers import EventTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import wheel_plant

from .phase4_m22_env_cfg import _e_flat_mask_term, arm21d2_env_cfg, arm21d2_runner_cfg

SLOW_ONLY = os.environ.get("XT_W33_FLAT_SLOW", "0") == "1"
SLOW_W = float(os.environ.get("XT_W33_SLOW_W", "35.0"))


def _e_flat_slow_mask_term(env):
    """Arm c (Codex round 2): teacher rows only on the slow plant, i.e. m22's flat-row mask without the hedge robots
    (free spin above XT_W33_SLOW_W) and without robots still early in the ramp."""
    out = _e_flat_mask_term(env)
    ww = env.__dict__.get("_xt_wheel_w")
    if ww is not None and "e_flat_mask" in env.extras:
        env.extras["e_flat_mask"] = env.extras["e_flat_mask"] & (ww <= SLOW_W + 1e-6)
    return out


def _floats(name: str, default: str) -> tuple[float, ...]:
    return tuple(float(v) for v in os.environ.get(name, default).split(","))


def w33_env_cfg(play: bool = False):
    cfg = arm21d2_env_cfg(play)
    if play:
        return cfg
    cfg.events["wheel_plant"] = EventTermCfg(
        func=wheel_plant,
        mode="reset",
        params={
            "w_start": _floats("XT_W33_W_START", "40,40"),
            "w_end": _floats("XT_W33_W_END", "33,35"),
            "ramp_iters": int(os.environ.get("XT_W33_RAMP", "450")),
            "steps_per_iter": int(os.environ.get("XT_W33_STEPS", "48")),
            "hedge_frac": float(os.environ.get("XT_W33_HEDGE", "0.15")),
            "hedge_range": _floats("XT_W33_HEDGE_RANGE", "35,40"),
            "d_frac": float(os.environ.get("XT_W33_D_FRAC", "0.3")),
            "n_frac": float(os.environ.get("XT_W33_N_FRAC", "0.3")),
            "mixed_q": _floats("XT_W33_MIXED_Q", "0.2,0.8"),
            "friction_range": _floats("XT_W33_FRICTION", "0.2,0.2"),
        },
    )
    if SLOW_ONLY and "e_flat_mask" in cfg.terminations:
        cfg.terminations["e_flat_mask"] = dataclasses.replace(cfg.terminations["e_flat_mask"], func=_e_flat_slow_mask_term)
    return cfg


def w33_runner_cfg():
    cfg = arm21d2_runner_cfg()
    cfg.run_name = os.environ.get("XT_D2_RUN", "w33")
    return cfg
