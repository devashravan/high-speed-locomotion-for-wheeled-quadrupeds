"""Phase16d runner config: Phase16c's runner warm-started from p16c_2200, with the signed walking cap.

* actor: ``BackWalkCapMirrorModel`` (``rl/phase16d_model.py``) = p16c_2200's network + the relaxed,
  direction-aware wheel cap (4 rad/s up to 1.5 m/s -> 38 at 3.0 m/s; >= 15 rad/s backward).
* algorithm: Phase16c's ``WalkPPO`` (walk_mix is already 1 in p16c_2200 and stays there).
* 2500 iterations; exploration, lr, entropy as Phase16c.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.tasks.velocity.mdp.phase16d import WALK_BACK, WALK_V0, WALK_V1, WALK_WHEEL

from .phase16c_rl_cfg import Phase16cModelCfg, Phase16cRunner, dhav1w_phase16c_runner_cfg
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase16dModelCfg(Phase16cModelCfg):
    walk_back: float = WALK_BACK
    class_name: str = "xterra_loco.mjlab.rl.phase16d_model:BackWalkCapMirrorModel"


class Phase16dRunner(Phase16cRunner):
    pass


def dhav1w_phase16d_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16c_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase16dModelCfg, cfg.actor, walk_wheel=WALK_WHEEL, walk_v0=WALK_V0, walk_v1=WALK_V1,
                         walk_back=WALK_BACK)
    cfg.max_iterations = int(os.environ.get("XT16D_ITERS", 2500))
    cfg.save_interval = int(os.environ.get("XT16D_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16d"
    return cfg
