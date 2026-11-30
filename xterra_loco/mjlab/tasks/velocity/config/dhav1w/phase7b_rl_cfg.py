"""Phase7b runner config: Phase7 + the gait-clock-aware actor (``rl/phase7b_model.py``)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase7_rl_cfg import AdaptiveModelCfg, Phase7Runner, dhav1w_phase7_runner_cfg
from .rl_cfg import _rebuild


@dataclass
class PhaseAdaptiveModelCfg(AdaptiveModelCfg):
    phase_group: str = "gait_phase"
    policy_dt: float = 0.02
    class_name: str = "xterra_loco.mjlab.rl.phase7b_model:PhaseAdaptiveModel"


class Phase7bRunner(Phase7Runner):
    pass


def dhav1w_phase7b_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase7_runner_cfg(stage=stage)
    cfg.actor = _rebuild(PhaseAdaptiveModelCfg, cfg.actor)
    cfg.max_iterations = int(os.environ.get("XT7_ITERS", 10000))
    cfg.experiment_name = "mjlab/dhav1w_phase7b"
    return cfg
