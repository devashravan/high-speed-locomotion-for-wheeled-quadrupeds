"""Wrapper-teacher kickstarting (DISTIL_PROGRESS.md §8): the v2 algorithm with v2 11800 + fixed corrections as
teacher A (the teammates' Approach B: the student drives, the teacher relabels every visited state).

On top of :func:`.moe_distil_a10_v2_rl_cfg.dhav1w_moe_distil_a10_v2_ppo_runner_cfg` (same networks and experiment
name, so ``--resume`` of the v2 run's ``model_11800`` works):

* ``teacher_path``: the wrapped JIT (``scripts/distil/make_wrapped_teacher.py``), reading the ``actor`` group (the
  same 720 values the student reads, so no hidden flag decides a label).
* Region: everything but stack episodes (the env routes every column; vx / vy / wz / payload / lag limits off).
* ``lambda_A`` 1 throughout after a 30-update warm-up; per-sample weight equal to v2's retention term. The teacher
  starts out equal to the student outside its edits, so the term only pulls where an edit acts.
* ``restart_on_load``: the v2 checkpoint's kickstart iteration and retention anchor are dropped; the anchor (stack
  episodes only) is model_11800 itself.
* All per-dimension multipliers 1 (v2 halved A10's wheels; the yaw edit lives in the wheel dims).
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import KickstartPpoCfg

from .moe_distil_a10_v2_rl_cfg import dhav1w_moe_distil_a10_v2_ppo_runner_cfg

WRAP_TEACHER_PATH = "runs/wrap_teacher/v2_11800_wrap.pt"  # relative to the repo root (train.py's cwd)
_OPEN = 100.0

WRAP_ALGORITHM = dict(
    teacher_obs_group="actor",
    a_coef_start=1.0,
    a_coef_end=1.0,
    a_anneal_iters=1,
    a_warmup_iters=30,
    a_min_vx=-_OPEN,
    a_max_vy=_OPEN,
    a_max_wz=_OPEN,
    a_max_payload_kg=_OPEN,
    a_max_lag_steps=int(_OPEN),
    teacher_action_weights=(),
    retention_action_weights=(),
    restart_on_load=True,
)


def dhav1w_moe_distil_wrap_ppo_runner_cfg(teacher_path: str = WRAP_TEACHER_PATH, **moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_distil_a10_v2_ppo_runner_cfg(teacher_path=teacher_path, **moe_kwargs)  # a deep copy
    assert type(cfg.algorithm) is KickstartPpoCfg, type(cfg.algorithm)
    cfg.algorithm = dataclasses.replace(cfg.algorithm, **WRAP_ALGORITHM)
    return cfg
