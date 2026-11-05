"""Phase5 runner configs: Phase4's teacher / student cfgs, renamed for Phase5.

Same networks and algorithms as Phase4 (``rl_cfg.py`` is not changed), so a
Phase4 teacher or student checkpoint loads into the Phase5 tasks directly.
"""

from __future__ import annotations

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .rl_cfg import dhav1w_phase4_student_runner_cfg, dhav1w_phase4_teacher_runner_cfg


def dhav1w_phase5_teacher_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    """Privileged teacher (PPO + symmetry) for the Phase5 env."""
    cfg = dhav1w_phase4_teacher_runner_cfg(stage=stage)
    cfg.max_iterations = 3000
    cfg.experiment_name = "mjlab/dhav1w_phase5_teacher"
    return cfg


def dhav1w_phase5_student_runner_cfg(stage: int = 7, finetune: bool = False) -> RslRlOnPolicyRunnerCfg:
    """Blind student for the Phase5 env: DAgger distillation, or PPO fine-tune."""
    cfg = dhav1w_phase4_student_runner_cfg(stage=stage, finetune=finetune)
    cfg.experiment_name = "mjlab/dhav1w_phase5_student" + ("_ft" if finetune else "")
    return cfg
