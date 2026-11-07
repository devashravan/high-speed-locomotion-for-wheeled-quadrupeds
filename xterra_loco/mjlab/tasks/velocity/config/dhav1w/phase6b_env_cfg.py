"""dhav1w ``phase6b`` env: Phase6 + fixes for what held the P6 teacher's cap under 5 m/s.

P6 teacher, final flat-easy exam: relative error 7.9 %, absolute 0.35 m/s
(both pass) but falls 14 % (the raise bar is 6 %), so the cap stalled at
4.65 m/s on flat and 4.86 fleet-wide. Phase6b keeps Phase6's observations,
actions, actuators and networks (P6 checkpoints load unchanged) and changes:

1. ``twist_ref`` (``mdp/phase6b_commands.py``): tracking rewards follow an
   acceleration-limited copy of the command (3 m/s^2 up, 4 m/s^2 down), so
   speeding up as hard as possible is no longer paid. The policy still
   observes the raw command.
2. Speed-aware PS push (``mdp/phase6b_events.py``): above 3.5 m/s commanded,
   pushes come up to 2x less often and the force range widens downward to
   75-250 N (the full 250 N push is still drawn). Unchanged below 3.5 m/s.
3. Exam fall bar above the rolling limit, per 30 s episode with pushes and
   yaw moments: raise < 10 % (was 6 %), lower > 20 % (was 15 %), hard drop
   > 30 % (was 25 %). Accuracy bars are unchanged.
4. ``adaptive_gait`` weight is ``XT6B_GAIT_W`` (default 0.75, as Phase6).

The distillation and fine-tune use the same env; the Phase6b runner adds a
per-cell ceiling (the teacher's grid) for the distillation only.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp.phase6b_commands import RampedReferenceCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.phase6b_curriculums import speed_grid_with_ceiling
from xterra_loco.mjlab.tasks.velocity.mdp.phase6b_events import speed_aware_push_impulse

from .phase6_env_cfg import ROLL_LIMIT, dhav1w_phase6_env_cfg

REF_ACCEL = 3.0    # m/s^2
REF_DECEL = 4.0    # m/s^2
REF_TRACKED = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy", "beyond_roll_speed_linear")
EXAM_6B = {"roll_limit": ROLL_LIMIT, "hi_fall_up": 0.10, "hi_fall_down": 0.20, "hard_fall_frac": 0.30}


def phase6b_gait_weight() -> float:
    return float(os.environ.get("XT6B_GAIT_W", 0.75))


def dhav1w_phase6b_env_cfg(
    play: bool = False,
    stage: int | None = None,
    role: str = "student",
    history: int | None = None,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase6_env_cfg(play=play, stage=stage, role=role, history=history)
    R = cfg.rewards

    # ---- 1. acceleration-limited tracking reference (rewards only) ----
    cfg.commands["twist_ref"] = RampedReferenceCommandCfg(source="twist", accel=REF_ACCEL, decel=REF_DECEL)
    for name in REF_TRACKED:
        if name in R:
            R[name].params = {**R[name].params, "command_name": "twist_ref"}

    # ---- 4. gait weight knob ----
    if "adaptive_gait" in R:
        R["adaptive_gait"].weight = phase6b_gait_weight()

    if play:
        return cfg

    # ---- 2. speed-aware PS push ----
    push = cfg.events.get("push_force")
    if push is not None:
        push.func = speed_aware_push_impulse
        push.params = {**push.params, "command_name": "twist", "v_on": 3.5, "v_full": 5.0,
                       "lo_scale": 0.5, "cooldown_scale": 2.0}

    # ---- 3. exam fall bar (accuracy bars unchanged) + ceiling-aware wrapper ----
    speed = cfg.curriculum["speed_levels"]
    speed.func = speed_grid_with_ceiling
    speed.params = {**speed.params, "exam_kwargs": dict(EXAM_6B)}
    return cfg
