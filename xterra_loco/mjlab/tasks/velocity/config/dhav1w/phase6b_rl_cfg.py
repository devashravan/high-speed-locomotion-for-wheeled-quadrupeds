"""Phase6b runner and student configs.

Same networks as Phase4-6 (``rl_cfg.py`` and ``phase6_rl_cfg.py`` unchanged),
so the P6 teacher and P6b students load into each other as before.

* ``Phase6bRunner``: Phase6's curriculum carry-over, plus a per-cell CEILING
  for the distillation run: right after the teacher's grid is carried over it
  is stored as ``_xt_speed_ceiling``, so the student's exam can lower and
  re-raise cells but never past the speeds the teacher earned (its labels
  are only trustworthy up to there). The fine-tune (``policy_gradient``) gets
  no ceiling: that is where the student can go past its teacher.
* distillation: 4000 iterations (P6: 3000) to close the imitation gap.
* fine-tune: 8000 iterations (P6: 6000), fall-adaptive teacher guidance.
"""

from __future__ import annotations

import os

import torch
from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase6_rl_cfg import Phase6Runner, dhav1w_phase6_student_runner_cfg, dhav1w_phase6_teacher_runner_cfg


class Phase6bRunner(Phase6Runner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        alg = train_cfg.get("algorithm", {}) if isinstance(train_cfg, dict) else {}
        distill = isinstance(alg, dict) and alg.get("policy_gradient") is False
        if not distill or os.environ.get("XTERRA_RESUME_FROM"):
            return   # fine-tune: no ceiling; resume: restored from the checkpoint
        uenv = getattr(self.env, "unwrapped", self.env)
        # Bring the grid in line with what was carried over first (a checkpoint
        # with only a fleet cap reseeds here), so the ceiling is the real grid.
        term = uenv.cfg.curriculum.get("speed_levels") if uenv.cfg.curriculum else None
        if term is not None:
            term.func(uenv, torch.zeros(0, dtype=torch.long, device=uenv.device), **term.params)
        grid = getattr(uenv, "_xt_speed_grid", None)
        if grid is None:
            return
        uenv._xt_speed_ceiling = list(grid)
        print(f"[INFO] Phase6b distillation: per-cell ceiling = teacher grid (max {max(grid):.2f} m/s)")


def dhav1w_phase6b_teacher_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase6_teacher_runner_cfg(stage=stage)
    cfg.max_iterations = 3000
    cfg.experiment_name = "mjlab/dhav1w_phase6b_teacher"
    return cfg


def dhav1w_phase6b_student_runner_cfg(stage: int = 7, finetune: bool = False) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase6_student_runner_cfg(stage=stage, finetune=finetune)
    cfg.max_iterations = 8000 if finetune else 4000
    cfg.experiment_name = "mjlab/dhav1w_phase6b_student" + ("_ft" if finetune else "")
    return cfg
