"""rl_ownfast stage r9s (1 Dec 2026, night): dash speed. The env is r7t2's, unchanged (phase4_r7_env_cfg.py); only the
trainer changes (rl/r9s_bc.py: r6 teachers + the r4 sprint teacher on rows commanded above 6.5 m/s)."""

from __future__ import annotations

from .phase4_r7_env_cfg import r7_env_cfg, r7t_runner_cfg


def r9_env_cfg(play: bool = False):
    return r7_env_cfg(play)


def r9s_runner_cfg():
    cfg = r7t_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r9s_bc:R9sBCPPO"
    cfg.run_name = "r9s"
    return cfg


def r9t_runner_cfg():
    cfg = r7t_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r9s_bc:R9tBCPPO"
    cfg.run_name = "r9t"
    return cfg


def r13_runner_cfg():
    """r13 (plan 35, Codex round 2): r9t + the sprint teacher's extra weight only on rows where it changes the target."""
    cfg = r7t_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r13_bc:R13BCPPO"
    cfg.run_name = "r13"
    return cfg


def r14_runner_cfg():
    """r14 (plan 36): r7t2's trainer (r5 band ended at 6.0 by the launcher) + a per-delay top-speed teacher above 6.0."""
    cfg = r7t_runner_cfg()
    cfg.algorithm.class_name = "xterra_loco.mjlab.rl.r14_bc:R14BCPPO"
    cfg.run_name = "r14"
    return cfg
