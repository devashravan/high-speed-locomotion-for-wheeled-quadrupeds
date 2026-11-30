"""Phase16j runner config: p16i_1000's network, warm-started from ``model_1000.pt``.

* algorithm: ``DualAnchorPPO`` (``xterra_loco/mjlab/rl/phase16j_model.py``): p16i_100's LEG actions
  as the target while running fast and straight (``XT16J_TEACHER_HI``, weight 0.5 -> 0.1 over 600
  updates), p16i_1000 itself below 3 m/s while walking / rolling straight (``XT16J_TEACHER_LO``,
  0.3), the actor frozen for the first 50 updates while the critic learns the new terms.
* lr 3e-5, KL 0.01, entropy 0.002, leg std floor 0.12 (as 16i); 2500 iterations, saved every 100.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16h_rl_cfg import AnchorPpoAlgorithmCfg
from .phase16i_rl_cfg import Phase16iRunner, dhav1w_phase16i_runner_cfg
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class DualAnchorPpoAlgorithmCfg(AnchorPpoAlgorithmCfg):
    class_name: str = "xterra_loco.mjlab.rl.phase16j_model:DualAnchorPPO"


class Phase16jRunner(Phase16iRunner):
    pass


def dhav1w_phase16j_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16i_runner_cfg(stage=stage)
    old = cfg.algorithm
    cfg.algorithm = _rebuild(
        DualAnchorPpoAlgorithmCfg, old, teacher_path="",
        actor_freeze_updates=int(_f("XT16J_FREEZE", 50)), anchor_lr=_f("XT16J_ANCHOR_LR", 1.0e-4),
        learning_rate=_f("XT16J_LR", 3.0e-5), desired_kl=_f("XT16J_KL", 0.01),
        entropy_coef=_f("XT16J_ENTROPY", 0.002))
    cfg.max_iterations = int(os.environ.get("XT16J_ITERS", 2500))
    cfg.save_interval = int(os.environ.get("XT16J_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16j"
    return cfg
