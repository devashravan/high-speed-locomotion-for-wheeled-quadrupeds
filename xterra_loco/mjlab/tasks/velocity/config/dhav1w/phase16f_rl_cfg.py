"""Phase16f runner config: Phase16e's runner (BackWalkCapMirrorModel, WalkPPO) warm-started from
p16e_700, with the policy's wheel cap raised 38 -> 39.5 rad/s (<= XTerra's 40; the env adds a steep
penalty from 39.5 on the measured wheel speed). 800 iterations, saved every 100."""

from __future__ import annotations

import os

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16b_env_cfg import WHEEL_SCALE

from .phase16d_rl_cfg import Phase16dModelCfg
from .phase16e_rl_cfg import Phase16eRunner, dhav1w_phase16e_runner_cfg
from .phase16f_env_cfg import WHEEL_CAP_16F
from .rl_cfg import _rebuild


class Phase16fRunner(Phase16eRunner):
    pass


def dhav1w_phase16f_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16e_runner_cfg(stage=stage)
    cap = min(float(os.environ.get("XT16F_WHEEL_CAP", WHEEL_CAP_16F)), 40.0)
    cfg.actor = _rebuild(Phase16dModelCfg, cfg.actor, wheel_cap=cap / WHEEL_SCALE)
    cfg.max_iterations = int(os.environ.get("XT16F_ITERS", 800))
    cfg.save_interval = int(os.environ.get("XT16F_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16f"
    return cfg
