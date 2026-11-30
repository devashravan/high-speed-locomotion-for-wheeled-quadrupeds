"""Phase8 runner config: Phase7b's adaptive PPO with the Phase8 gait clock in the actor."""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase7b_rl_cfg import Phase7bRunner, PhaseAdaptiveModelCfg, dhav1w_phase7b_runner_cfg
from .phase8_env_cfg import phase8_gait_freq
from .rl_cfg import _rebuild


@dataclass
class Phase8ModelCfg(PhaseAdaptiveModelCfg):
    gait_freq: tuple[float, float, float, float] = (1.6, 0.40, 2.0, 4.0)
    """(f0, k, f_min, f_max) of the gait clock; the exported policy advances its own clock with these."""


class Phase8Runner(Phase7bRunner):
    """Phase7b runner. The speed grid is NOT carried from the donor unless
    ``XT_CURRICULUM_FROM`` names a checkpoint: Phase8 has 13 terrain columns and
    seeds its own grid (``train_phase8.sh`` sets ``XT_CURRICULUM_FROM=none``)."""


def dhav1w_phase8_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase7b_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase8ModelCfg, cfg.actor, gait_freq=phase8_gait_freq())
    cfg.max_iterations = int(os.environ.get("XT8_ITERS", 8000))
    cfg.experiment_name = "mjlab/dhav1w_phase8"
    return cfg
