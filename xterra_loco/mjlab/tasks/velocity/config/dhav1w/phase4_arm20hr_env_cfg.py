"""Arm 20h-R (24 Nov night, ChatGPT round 32; the team lead: "if results are promising, improve on this one instead of dropping
it"): targeted late-obstacle repair of Arm 20h, resumed from 20h @380.

20h @380 kept the launch gains (dip 9.8 / 8.7 deg, 100 m 17.58 / 17.49 s, official /93 76) but noisy E fell 18 -> 13 / 18:
all five failures are wheel-wheel brushes 48-99 m into the run (12-29 s after the command), not in the 1.2 s imitation
window; 20h @384 cut the obstacle wheel minimum to 168.1 mm. The blind actor cannot tell an obstacle launch from a flat
one, so the launch teacher and the obstacle anchor meet on the same states at the start; the repair therefore targets the
LATE obstacle states where the wheels actually close up.

Risk mask (this env): unloaded envs on the obstacle tiles, at least 3 s after the command, whose same-side 3-D
wheel-centre distance is below 0.23 m (a training threshold, not an acceptance threshold). EstimatorPPO dilates it 10
policy steps (200 ms) back within the episode and adds L_risk = mean (mu - mu_370)^2 over those samples to the anchor2
loss (same optimizer, same donor). The donor of every anchor is 20d @370, loaded explicitly. Rewards, launch BC and the
other anchors as Arm 20h; no critic warm-up (rewards unchanged); 15 updates.
"""
import os

import torch
from mjlab.managers import TerminationTermCfg

from .phase4_arm20e_env_cfg import _since
from .phase4_arm20g_env_cfg import _loaded, _spacing
from .phase4_arm20h_env_cfg import OBSTACLE_COL, _tile_col, arm20h_env_cfg, arm20h_runner_cfg

RISK_D, RISK_AFTER_S = 0.23, 3.0
ANCHOR_REF = os.environ.get(
    "XT_ANCHOR_REF", "~/claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-24_20-21-56_arm20d/model_370.pt")
A20HR_ITERS = 15


def _a20hr_risk(env):
    pos, _ = _spacing(env)
    d = torch.minimum((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1))
    m = (_tile_col(env) == OBSTACLE_COL) & ~_loaded(env) & (_since(env) >= RISK_AFTER_S) & (d < RISK_D)
    env.extras["risk_mask"] = m
    return torch.zeros_like(m, dtype=torch.bool)


def arm20hr_env_cfg(play=False):
    cfg = arm20h_env_cfg(play)
    if play:
        return cfg
    cfg.terminations["risk_mask"] = TerminationTermCfg(func=_a20hr_risk)
    return cfg


def arm20hr_runner_cfg():
    cfg = arm20h_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20hr"
    cfg.max_iterations = A20HR_ITERS
    a = cfg.algorithm
    a.actor_freeze_updates = 0
    a.anchor_ref_path = ANCHOR_REF
    a.risk_mask_key = "risk_mask"
    a.risk_dilate_steps = 10
    a.risk_min_samples = 64
    return cfg
