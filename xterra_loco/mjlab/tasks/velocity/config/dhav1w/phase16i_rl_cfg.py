"""Phase16i runner config: p16h_1400's network and PPO, warm-started from ``model_1400.pt``.

* actor: 16h's ``MirrorCapEstimatorModel`` (39.5 rad/s wheel cap, mirror average), unchanged.
* algorithm: 16h's ``AnchorPPO`` with NO teacher by default: the anchor would pull back to p1_2159's
  / p16h's rolling-only low-speed gait, the thing this phase changes. The actor is frozen for the
  first 50 updates while the critic learns the new terms. ``XT16I_TEACHER=<jit>`` turns an anchor on.
* learning rate 3e-5 (16h 1e-5: a new low-speed gait needs more room), entropy 0.002, leg std
  floor 0.12 so the legs keep exploring a stride.
* 1500 iterations, saved every 100.
"""

from __future__ import annotations

import os

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16h_rl_cfg import Phase16hRunner, dhav1w_phase16h_runner_cfg
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class Phase16iRunner(Phase16hRunner):
    pass


def dhav1w_phase16i_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    os.environ.setdefault("XT16H_STD_LEG_MIN", os.environ.get("XT16I_STD_LEG_MIN", "0.12"))
    cfg = dhav1w_phase16h_runner_cfg(stage=stage)
    cfg.algorithm = _rebuild(
        type(cfg.algorithm), cfg.algorithm,
        teacher_path=os.environ.get("XT16I_TEACHER", ""), anchor_w0=_f("XT16I_ANCHOR_W0", 0.3),
        anchor_w1=_f("XT16I_ANCHOR_W1", 0.0), anchor_fade_updates=int(_f("XT16I_ANCHOR_FADE", 500)),
        actor_freeze_updates=int(_f("XT16I_FREEZE", 50)),
        learning_rate=_f("XT16I_LR", 3.0e-5), desired_kl=_f("XT16I_KL", 0.01),
        entropy_coef=_f("XT16I_ENTROPY", 0.002))
    cfg.max_iterations = int(os.environ.get("XT16I_ITERS", 1500))
    cfg.save_interval = int(os.environ.get("XT16I_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16i"
    return cfg
