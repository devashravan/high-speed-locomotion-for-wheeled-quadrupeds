"""WheelW stage RL config: the m22 copy-stage runner config with WheelTrackBCPPO (teacher sees the wheel speeds
rescaled to the 40 rad/s wheel, see xterra_loco/mjlab/rl/wheel_bc.py). Network, PPO settings and the copy-stage env
vars (XT_Y_BC, XT_D2_*, XT_B_LR, ...) are the same as ObjD2."""

from __future__ import annotations

import copy

from .phase4_arm21s_env_cfg import arm21d2_runner_cfg


def wheelw_runner_cfg():
    cfg = copy.deepcopy(arm21d2_runner_cfg())
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.wheel_bc:WheelTrackBCPPO"
    return cfg
