"""Plan 39 W1 (3 Dec 2026): m22 @5342 on the organisers' 33-35 rad/s wheel.

m22's own task (phase4_m22_env_cfg.arm21d2_env_cfg, its env vars set by scripts/rl_ownfast/w33.env) plus the
``wheel_plant`` reset event: each robot draws a wheel free-spin speed W and a split between extra damping and a weaker
motor (mdp/domain_randomization.py). The W band ramps from 40 to [33, 35] over XT_W33_RAMP iterations, then holds;
XT_W33_HEDGE of the robots keep W in (35, 40]. The copy loss is m22's (rl/joint_bc_m22.py) with the W33 options.
Network, actor obs, actions and deploy contract unchanged.
"""

from __future__ import annotations

import os

from mjlab.managers import EventTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import wheel_plant

from .phase4_m22_env_cfg import arm21d2_env_cfg, arm21d2_runner_cfg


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
    return cfg


def w33_runner_cfg():
    cfg = arm21d2_runner_cfg()
    cfg.run_name = os.environ.get("XT_D2_RUN", "w33")
    return cfg
