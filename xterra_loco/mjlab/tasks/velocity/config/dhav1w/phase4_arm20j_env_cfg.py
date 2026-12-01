"""Arm 20j (24 Nov night, the team lead: "do it, but ask design review too"): attribution run for the flat-sprint wheel-spacing guards.

20d @370 was trained before the team lead's spacing rule and is the reference every later model is judged against. Arm 20h
changed two things at once - the Robust3 launch imitation and the flat-sprint spacing guards - and lost step spacing
(paired 54-run noisy E set at @384: lowest-3 mean 150.8 mm against the parent's 178.9, self-contacts 12 against 1).
20j keeps everything of 20h except the launch imitation, so any obstacle change here comes from the spacing guards and
the anchors alone:
  fore-aft band   -0.5 w_v  0.3 s mean within +-60 mm of 537 mm      (unloaded flat sprints, not standing)
  min gap         -1.0 w_v  3-D same-side distance below 0.28 m      (unloaded flat sprints, not standing)
  anchors         standing BC; sprint anchor from 3 s after the command; obstacle / payload anchor toward @370
From 20d @370, 50 updates, lr 1e-5, critic warm-up 5.
"""
from .phase4_arm20h_env_cfg import arm20h_env_cfg, arm20h_runner_cfg

A20J_ITERS = 50


def arm20j_env_cfg(play=False):
    cfg = arm20h_env_cfg(play)
    if play:
        return cfg
    del cfg.terminations["launch_w"]
    return cfg


def arm20j_control_env_cfg(play=False):
    """design review: matched control - Arm 20j's pipeline (anchors, standing BC, onset clock) without the two
    spacing rewards, so 20j's effect on obstacle spacing can be attributed to the spacing terms alone."""
    cfg = arm20j_env_cfg(play)
    if play:
        return cfg
    del cfg.rewards["a20h_fore_aft"]
    del cfg.rewards["a20h_min_gap"]
    return cfg


def arm20j_control_runner_cfg():
    cfg = arm20j_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20jc"
    cfg.max_iterations = 25
    return cfg


def arm20j_runner_cfg():
    cfg = arm20h_runner_cfg()
    cfg.experiment_name = "mjlab/dhav1w_phase4_arm20j"
    cfg.max_iterations = A20J_ITERS
    a = cfg.algorithm
    a.launch_bc_weight_key = None
    a.launch_bc_teacher = None
    return cfg
