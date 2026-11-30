"""Phase16e runner config: Phase16d's runner (BackWalkCapMirrorModel, WalkPPO) warm-started from
p16d_1600; a short run (1000 iterations, saved every 100): Phase16d's best checkpoint came early."""

from __future__ import annotations

import os

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16d_rl_cfg import Phase16dRunner, dhav1w_phase16d_runner_cfg


class Phase16eRunner(Phase16dRunner):
    pass


def dhav1w_phase16e_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16d_runner_cfg(stage=stage)
    cfg.max_iterations = int(os.environ.get("XT16E_ITERS", 1000))
    cfg.save_interval = int(os.environ.get("XT16E_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16e"
    return cfg
