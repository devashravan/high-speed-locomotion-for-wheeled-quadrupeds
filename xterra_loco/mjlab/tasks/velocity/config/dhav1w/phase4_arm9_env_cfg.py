"""Arm 9 (24 Nov): arm 8's loaded uneven lane, plus an anchor that keeps Stab2-250's sprint.

Why (CHANGES.md, 24 Nov day): every fine-tune of Stab2-250 lost its 6 m/s sprint, the matched control included, and arm 8
(this lane, from Stab2-250) did too (100 m 18.08 -> 19.58 s by update ~150). Stab2-250 falls with 10 kg at whole-robot
(+7, 0, +14) cm on 10 cm uneven at EVERY speed tried (4.0, 4.5, 5.0, 6.0 m/s; slow nose-down divergence over ~0.8 s),
while teammate A's Robust3 stays up at 6.0, so the case is passable. Changes from arm 8:

1. ``anchor_mask``: a per-step term (never terminates) that flags unloaded pure flat sprinters for
   ``EstimatorPPO``'s masked anchor (own Adam, pulls only those states toward the start policy).
2. Loaded lane commands U(3.0, 6.5) instead of U(5.5, 6.5) (the fall does not depend on speed: learn balance first).
3. ``lane_tilt``: a small cost on body tilt beyond 10 deg, loaded lane only, so the 8-27 deg onset is paid before the
   70 deg fall ends the episode (Codex round 68 d). Symmetric in sign: it cannot reward the dive by a sign slip.
"""

import math

import torch
from mjlab.managers import RewardTermCfg, TerminationTermCfg

from .phase4_arm8_env_cfg import arm8_env_cfg, arm8_runner_cfg

ANCHOR_MIN_VX = 4.0        # anchor the sprint, acceleration included (Codex round 68 c)
ANCHOR_MAX_DY = 1.0        # still on the flat column's centreline [m]


def anchor_mask_term(env, loaded_col):
    """Write ``env.extras['anchor_mask']`` (unloaded pure flat sprints); terminate nothing."""
    terrain = env.scene.terrain
    dy = (env.scene["robot"].data.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1]).abs()
    vx = env.command_manager.get_command("twist")[:, 0]
    mask = (env._xt_pure & ~env._xt_loaded & (terrain.terrain_types != loaded_col)
            & (vx >= ANCHOR_MIN_VX) & (dy < ANCHOR_MAX_DY))
    env.extras["anchor_mask"] = mask
    return torch.zeros_like(mask)


def lane_tilt_sq(env, loaded_col, limit_deg):
    """(|pitch| - limit)^2 [rad^2] for robots on the loaded lane, 0 elsewhere; pitch from body-frame gravity."""
    g = env.scene["robot"].data.projected_gravity_b
    pitch = torch.asin(g[:, 0].clamp(-1.0, 1.0)).abs()
    excess = (pitch - math.radians(limit_deg)).clamp_min(0.0)
    return torch.where(env.scene.terrain.terrain_types == loaded_col, excess ** 2, torch.zeros_like(excess))


def arm9_env_cfg(play=False):
    cfg = arm8_env_cfg(play)
    if play:
        return cfg
    col = cfg.terminations["arm8_finish"].params["loaded_col"]
    cfg.commands["twist"].dash_range = (3.0, 6.5)
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=anchor_mask_term, params={"loaded_col": col})
    cfg.rewards["lane_tilt"] = RewardTermCfg(func=lane_tilt_sq, weight=-3.0,
                                             params={"loaded_col": col, "limit_deg": 10.0})
    return cfg


def arm9_runner_cfg(anchor_epochs=1):
    cfg = arm8_runner_cfg()
    cfg.experiment_name = cfg.experiment_name.replace("arm8", "arm9")
    a = cfg.algorithm
    a.anchor_mask_key = "anchor_mask"
    a.anchor_lambda = a.anchor_lambda_end = 1.0
    a.anchor_learning_rate = 1e-5      # 8 masked steps per pass (num_mini_batches) against PPO's 40
    a.anchor_epochs = anchor_epochs
    return cfg
