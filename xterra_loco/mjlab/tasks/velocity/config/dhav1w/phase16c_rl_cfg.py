"""Phase16c runner config: Phase16b's runner warm-started from p16b_2700, with the walking actor.

* actor: ``WalkCapMirrorModel`` (``rl/phase16c_model.py``) = p16b_2700's network + a wheel cap that
  depends on the commanded speed (3 rad/s up to 2 m/s, 38 rad/s from 3.5 m/s), exported with it.
* algorithm: ``WalkPPO`` = AdaptivePPO that blends that cap in over ``walk_ramp_updates`` updates.
* exploration, lr, entropy, 3000 iterations as Phase16b.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.tasks.velocity.mdp.phase16c import WALK_RAMP_ITERS, WALK_V0, WALK_V1, WALK_WHEEL

from .phase7_rl_cfg import AdaptivePpoAlgorithmCfg
from .phase16b_rl_cfg import Phase16bModelCfg, Phase16bRunner, dhav1w_phase16b_runner_cfg
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase16cModelCfg(Phase16bModelCfg):
    walk_wheel: float = WALK_WHEEL
    walk_v0: float = WALK_V0
    walk_v1: float = WALK_V1
    class_name: str = "xterra_loco.mjlab.rl.phase16c_model:WalkCapMirrorModel"


@dataclass
class WalkPpoAlgorithmCfg(AdaptivePpoAlgorithmCfg):
    walk_ramp_updates: int = WALK_RAMP_ITERS
    class_name: str = "xterra_loco.mjlab.rl.phase16c_model:WalkPPO"


class Phase16cRunner(Phase16bRunner):
    pass


def dhav1w_phase16c_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16b_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase16cModelCfg, cfg.actor, walk_wheel=_f("XT16C_WALK_WHEEL", WALK_WHEEL))
    cfg.algorithm = _rebuild(WalkPpoAlgorithmCfg, cfg.algorithm,
                             walk_ramp_updates=int(_f("XT16C_WALK_RAMP", WALK_RAMP_ITERS)))
    cfg.max_iterations = int(os.environ.get("XT16C_ITERS", 3000))
    cfg.save_interval = int(os.environ.get("XT16C_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16c"
    return cfg
