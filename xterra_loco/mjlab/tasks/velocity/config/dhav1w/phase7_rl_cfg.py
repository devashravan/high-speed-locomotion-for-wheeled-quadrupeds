"""Phase7 runner config and runner (single-stage adaptive PPO + CaT).

* actor  : :class:`xterra_loco.mjlab.rl.phase7_adaptive.AdaptiveModel` (Phase4-6
           ``StudentModel`` policy path + extrinsics decoder), 24-frame history.
* algo   : :class:`xterra_loco.mjlab.rl.phase7_adaptive.AdaptivePPO` (PPO + left-right
           symmetry + velocity estimator + extrinsics regression + CaT soft terminations).
* runner : ``Phase7Runner`` = Phase6's curriculum carry-over + wires the env's CaT
           probability into the algorithm.

No teacher: ``XTERRA_TEACHER`` is ignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase6_rl_cfg import Phase6Runner
from .rl_cfg import (
    StudentModelCfg,
    SymmetricEstimatorPpoAlgorithmCfg,
    _rebuild,
    _symmetry_cfg,
    dhav1w_phase3_ppo_runner_cfg,
)


@dataclass
class AdaptiveModelCfg(StudentModelCfg):
    extrinsics_group: str = "extrinsics"
    decoder_hidden_dims: tuple[int, ...] = (128,)
    decoder_activation: str = "elu"
    class_name: str = "xterra_loco.mjlab.rl.phase7_adaptive:AdaptiveModel"


@dataclass
class AdaptivePpoAlgorithmCfg(SymmetricEstimatorPpoAlgorithmCfg):
    extrinsics_coef: float = 1.0
    extrinsics_learning_rate: float = 5.0e-4
    extrinsics_epochs: int = 1
    cat_enabled: bool = True
    class_name: str = "xterra_loco.mjlab.rl.phase7_adaptive:AdaptivePPO"


class Phase7Runner(Phase6Runner):
    """Phase6 carry-over (``XT_CURRICULUM_FROM`` or the ``--warm_start`` checkpoint) + CaT wiring."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        # Phase6Runner falls back to XTERRA_TEACHER as a curriculum source; Phase7 has no teacher.
        os.environ.pop("XTERRA_TEACHER", None)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        uenv = getattr(self.env, "unwrapped", self.env)
        if hasattr(self.alg, "cat_source"):
            self.alg.cat_source = lambda: getattr(uenv, "_xt_cat_delta", None)
            print("[INFO] Phase7: CaT soft terminations wired (env._xt_cat_delta -> returns)")


def dhav1w_phase7_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase3_ppo_runner_cfg(stage=stage)
    cfg.actor = _rebuild(AdaptiveModelCfg, cfg.actor)
    cfg.algorithm = _rebuild(AdaptivePpoAlgorithmCfg, cfg.algorithm, symmetry_cfg=_symmetry_cfg())
    # Start low and let the adaptive (KL) schedule raise it. At the inherited 1e-3, the
    # FIRST minibatch step of a fresh Adam moved a warm-started policy's action mean
    # by ~0.3-0.6 per joint (KL ~20 vs desired 0.01): the donor gait was wrecked on
    # iteration 0. The schedule settles at ~2-5e-5 either way (measured).
    cfg.algorithm.learning_rate = float(os.environ.get("XT7_LR", 1.0e-5))
    cfg.max_iterations = int(os.environ.get("XT7_ITERS", 10000))
    cfg.experiment_name = "mjlab/dhav1w_phase7"
    return cfg
