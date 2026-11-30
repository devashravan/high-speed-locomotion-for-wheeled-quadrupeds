"""Phase16g runner config: Phase16f's runner warm-started from p16f_500, with the actor's own gait
clock slowed to the sprint reference's frequencies at speed (exported with the policy) and the 39.5 rad/s wheel cap
kept. 1200 iterations, saved every 100."""

from __future__ import annotations

import os

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16b_env_cfg import WHEEL_SCALE
from .phase16d_rl_cfg import Phase16dModelCfg
from .phase16f_env_cfg import WHEEL_CAP_16F
from .phase16f_rl_cfg import Phase16fRunner, dhav1w_phase16f_runner_cfg
from .phase16g_env_cfg import gait_freq16g
from .rl_cfg import _rebuild


class Phase16gRunner(Phase16fRunner):
    pass


def dhav1w_phase16g_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16f_runner_cfg(stage=stage)
    cap = min(float(os.environ.get("XT16G_WHEEL_CAP", WHEEL_CAP_16F)), 40.0)
    cfg.actor = _rebuild(Phase16dModelCfg, cfg.actor, wheel_cap=cap / WHEEL_SCALE, gait_freq=gait_freq16g())
    cfg.max_iterations = int(os.environ.get("XT16G_ITERS", 1200))
    cfg.save_interval = int(os.environ.get("XT16G_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16g"
    return cfg
