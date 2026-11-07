"""Phase6 runner configs and runner.

Same networks as Phase4/5 (``rl_cfg.py`` is not changed), so Phase5 teacher and
student checkpoints load into the Phase6 tasks directly. Added:

* ``Phase6Runner``: carries the speed grid and terrain levels from one stage to
  the next. A warm start or a fresh student run used to restart the curriculum
  at 0.5 m/s and spend about a third of the run climbing back.
* the fine-tune uses :class:`xterra_loco.mjlab.rl.phase6_guidance.AdaptiveDistillPPO`
  (teacher pull follows the student's fall rate).
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

import torch
from mjlab.rl import RslRlOnPolicyRunnerCfg

from .rl_cfg import (
    DistillPpoAlgorithmCfg,
    Dhav1wVelocityRunner,
    dhav1w_phase4_student_runner_cfg,
    dhav1w_phase4_teacher_runner_cfg,
)

CURRICULUM_FROM_ENV = "XT_CURRICULUM_FROM"
_CARRY_KEYS = ("_xt_speed_grid", "_xt_speed_grid_stats", "_xt_speed_cap_x")


class Phase6Runner(Dhav1wVelocityRunner):
    """Dhav1w runner + curriculum carry-over between Phase6 stages.

    Unless the run is a full resume (``--resume_from``, which restores
    everything itself), the speed grid and terrain levels are copied from, in
    order of preference: ``XT_CURRICULUM_FROM``, the ``--warm_start``
    checkpoint, or the ``XTERRA_TEACHER`` checkpoint. Exam windows, strike
    counts and cooldowns start fresh. Set ``XT_CURRICULUM_FROM=none`` to start
    from the configured seed instead.
    """

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        if os.environ.get("XTERRA_RESUME_FROM"):
            return
        src = os.environ.get(CURRICULUM_FROM_ENV)
        if src is None:
            src = os.environ.get("XTERRA_WARM_START") or os.environ.get("XTERRA_TEACHER")
        if not src or src.lower() == "none":
            return
        if not os.path.isfile(src):
            print(f"[WARN] Phase6 curriculum carry-over: {src} not found; starting from the seed")
            return
        self._carry_curriculum(src)

    def _carry_curriculum(self, path: str) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        if not uenv.cfg.curriculum:
            return
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        xt = {k: v for k, v in (ckpt.get("xt_curriculum") or {}).items() if k in _CARRY_KEYS}
        if "_xt_speed_grid" in xt:
            n = len(xt["_xt_speed_grid"])
            xt["_xt_speed_grid_last"] = [0] * n
            xt["_xt_speed_grid_strikes"] = [0] * n
        if xt:
            self._restore_curriculum(xt)
        terrain = ckpt.get("xt_terrain") or {}
        if terrain:
            self._restore_terrain(terrain)   # also re-derives the caps
        else:
            term = uenv.cfg.curriculum.get("speed_levels")
            if term is not None:
                no_ids = torch.zeros(0, dtype=torch.long, device=uenv.device)
                term.func(uenv, no_ids, **term.params)
        print(f"[INFO] Phase6: curriculum carried over from {path} "
              f"({'grid' if '_xt_speed_grid' in xt else 'fleet cap only'}"
              f"{', terrain levels' if terrain else ''})")


@dataclass
class AdaptiveDistillPpoAlgorithmCfg(DistillPpoAlgorithmCfg):
    """Cfg for :class:`xterra_loco.mjlab.rl.phase6_guidance.AdaptiveDistillPPO`."""

    guidance_gain: float = 0.5
    guidance_max: float = 1.0
    ref_updates: int = 50
    fall_ema: float = 0.95
    class_name: str = "xterra_loco.mjlab.rl.phase6_guidance:AdaptiveDistillPPO"


def dhav1w_phase6_teacher_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    """Privileged teacher (PPO + symmetry). 6000 more iterations on resume."""
    cfg = dhav1w_phase4_teacher_runner_cfg(stage=stage)
    cfg.max_iterations = 6000
    cfg.experiment_name = "mjlab/dhav1w_phase6_teacher"
    return cfg


def dhav1w_phase6_student_runner_cfg(stage: int = 7, finetune: bool = False) -> RslRlOnPolicyRunnerCfg:
    """Blind student: DAgger distillation (3000), or fall-adaptive fine-tune (6000)."""
    cfg = dhav1w_phase4_student_runner_cfg(stage=stage, finetune=finetune)
    if finetune:
        old = cfg.algorithm
        kw = {f.name: getattr(old, f.name) for f in dataclasses.fields(old) if f.name != "class_name"}
        kw.update(bc_coef=0.5, bc_coef_end=0.05, bc_decay_updates=2000)
        cfg.algorithm = AdaptiveDistillPpoAlgorithmCfg(**kw)
        cfg.max_iterations = 6000
    else:
        cfg.max_iterations = 3000
    cfg.experiment_name = "mjlab/dhav1w_phase6_student" + ("_ft" if finetune else "")
    return cfg
