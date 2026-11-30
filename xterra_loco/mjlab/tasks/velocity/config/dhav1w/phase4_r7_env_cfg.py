"""rl_ownfast stage r7 (1 Dec 2026): the r6 env plus the per-env actuator delay passed to the trainer (as r5).

r7t (rl/r7_bc.py) runs r6's lateral and hip-hold teachers together with r5's per-delay mid-speed teacher, which needs
``extras["r5_lag"]``. Nothing else changes; the actor does not observe the delay.
"""

from __future__ import annotations

from mjlab.managers import TerminationTermCfg

from . import phase4_r6_env_cfg as r6
from .phase4_r5_env_cfg import _r5_lag_term


def r7_env_cfg(play: bool = False):
    cfg = r6.r6_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["r5_lag"] = TerminationTermCfg(func=_r5_lag_term)
    return cfg


def r7t_runner_cfg():
    cfg = r6.r6a_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r7_bc:R7BCPPO"
    cfg.run_name = "r7t"
    return cfg
