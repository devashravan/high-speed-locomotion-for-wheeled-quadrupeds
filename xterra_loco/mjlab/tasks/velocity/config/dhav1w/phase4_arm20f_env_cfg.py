"""Arm 20f (24 Nov evening, ChatGPT rounds 25-26): closed-loop launch imitation of teammate A's Robust3.

Every policy of our own lineage dips the nose 12-13 deg in the launch (arm 10 to 20d); Robust3 dips ~5 deg and reaches
4 m/s ~0.45 s sooner. Evaluator handover test (collab/tools/handover_exam.sh): Robust3 driving the first 2.5 s after the
command (fade 2.0 -> 2.5 s), then 20d @370, ran the 100 m in 17.48 / 17.32 s (official / noisy) against 17.66 / 17.58,
dip 7.0 / 5.1 deg against 11.9 / 11.2, cruise untouched; leg-only handover was worse, so all 16 actions are imitated.

The teacher reads the SAME observation terms as our actor (both deploy.yaml files are identical there) with a 12-frame
history instead of 6. EstimatorPPO builds that history from the newest frame of the actor's own observation (same noise
realisation, round 26) and queries the frozen teacher on the student-visited states at act() time; the teacher never runs
at deployment. This env adds only the fade weight m(t) (extras["launch_w"]) and the onset-based sprint anchor mask of
Arm 20e (no anchoring in the first 3 s after the command). Rewards: the exact Arm 20d set. Parent 20d @370.

``add_teacher_obs`` (a mjlab observation group with history 12) is for validation only (tools/teacher_drive_check.py,
tools/teacher_hist_check.py): Robust3 driving the training env through it launched like on the evaluator (dip 7.5 deg
mean, t4 1.35 s; 20d @370 10.0 deg / 1.75 s).
"""
import copy
import os

import torch
from mjlab.managers import TerminationTermCfg

from .phase4_arm20a_env_cfg import _fast_flat_unloaded, arm20d_env_cfg, arm20d_runner_cfg
from .phase4_arm20e_env_cfg import _a20e_anchor_mask, _since

TEACHER_HISTORY = 12
TEACHER_GROUP = "teacher"
TEACHER_JIT = os.environ.get("XT_LAUNCH_TEACHER", "~/claude_stab/ckpt/rith_robust3/model_1000_jit.pt")
FULL_S, END_S = 2.0, 2.5
A20F_ITERS = 75


def add_teacher_obs(cfg, history=TEACHER_HISTORY):
    """Validation only: a copy of the actor observation group (same terms, scales, clips, noise), longer history."""
    g = copy.deepcopy(cfg.observations["actor"])
    g.history_length = int(history)
    cfg.observations[TEACHER_GROUP] = g
    return cfg


def launch_weight(s):
    """m(t): 1 for 0 <= t <= 2.0 s after the command, linear to 0 at 2.5 s, 0 before onset and after."""
    w = ((END_S - s) / (END_S - FULL_S)).clamp(0.0, 1.0)
    return torch.where(s >= 0.0, w, torch.zeros_like(s))


def _launch_w_term(env):
    """Write env.extras["launch_w"] for unloaded fast flat sprints; terminate nothing."""
    s = _since(env)
    w = torch.where(_fast_flat_unloaded(env), launch_weight(s), torch.zeros_like(s))
    env.extras["launch_w"] = w
    return torch.zeros_like(w, dtype=torch.bool)


def arm20f_env_cfg(play=False):
    cfg = arm20d_env_cfg(play)
    if play:
        return cfg
    flat_col = cfg.terminations["anchor_mask"].params["flat_col"]
    cfg.terminations["anchor_mask"] = TerminationTermCfg(func=_a20e_anchor_mask, params={"flat_col": flat_col})
    cfg.terminations["launch_w"] = TerminationTermCfg(func=_launch_w_term)
    return cfg


def arm20f_runner_cfg():
    cfg = arm20d_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20f"
    cfg.max_iterations = A20F_ITERS
    a = cfg.algorithm
    a.launch_bc_weight_key = "launch_w"
    a.launch_bc_teacher = TEACHER_JIT
    a.launch_bc_learning_rate = 1e-5
    a.launch_bc_term_dims = (3, 3, 3, 16, 16, 16, 3)
    a.launch_bc_teacher_history = TEACHER_HISTORY
    a.launch_bc_obs_group = "actor"
    return cfg
