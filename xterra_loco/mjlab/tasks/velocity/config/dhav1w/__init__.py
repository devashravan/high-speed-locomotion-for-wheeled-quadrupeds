"""Register the xTerra DHAV-1W (wheeled) high-speed velocity task.

Registers ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: phase1's
obs/action/reward contract on the high-speed terrain (25 deg slope columns,
uneven ramping to 0.10 m, a 0.20-share 2 m drop). The speed curriculum ramps x
from 0.5 to 1.0 m/s -- a starting baseline, not a ceiling. Pure ROLLING tops out
at WHEEL_MAX_SPEED 40 rad/s x 0.086 m = 3.44 m/s, but that bounds the wheels
rather than the robot, which can also propel itself with its legs; see the
headroom note in ``phase1_highspeed_env_cfg.py``.

Training is stock PPO on a plain MLP actor-critic (``rl/runner.py``); the runner
subclass only asserts the interleaved deploy contract at startup (see
``rl_cfg.py``).
"""

import os
import sys

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .phase2_env_cfg import dhav1w_phase2_env_cfg
from .phase3_env_cfg import (
    STUDENT_GAIT_DEFAULT,
    dhav1w_phase3_env_cfg,
    dhav1w_phase3_eval_contact_env_cfg,
    dhav1w_phase3_sprint_env_cfg,
    dhav1w_phase3_sprint2_env_cfg,
    dhav1w_phase3_course_env_cfg,
    dhav1w_phase3_robust_env_cfg,
    dhav1w_phase3_turn_env_cfg,
    dhav1w_phase3_tg_student_env_cfg,
    dhav1w_phase3_tg_teacher_env_cfg,
    parse_student_gait,
    phase3_stage,
)
from .rl_cfg import (
    Dhav1wTGStudentRunner,
    Dhav1wTGTeacherRunner,
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_phase2_ppo_runner_cfg,
    dhav1w_phase3_ppo_runner_cfg,
    dhav1w_phase3_sprint2_ppo_runner_cfg,
    dhav1w_phase3_tg_student_runner_cfg,
    dhav1w_phase3_tg_teacher_ppo_runner_cfg,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase2: velocity-estimator actor + tracking-gated speed / terrain curricula
# (see phase2_env_cfg.py). Separate task so phase1 checkpoints stay loadable.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_env_cfg(),
    play_env_cfg=dhav1w_phase2_env_cfg(play=True),
    rl_cfg=dhav1w_phase2_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3: stairs, energy, stepping, sideways (see phase3_env_cfg.py). The stage
# (1-8, cumulative) comes from the env var XT_STAGE, read here at registration.
_P3_STAGE = phase3_stage()
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_env_cfg(stage=_P3_STAGE),
    play_env_cfg=dhav1w_phase3_env_cfg(play=True, stage=_P3_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_P3_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# The EvalContact/Sprint/Sprint2 family is PINNED to stage 5 (the stage model_9799 and model_11000
# were trained at): phase3_stage() defaults to 8 when XT_STAGE is unset, which would silently add
# stage-6/7/8 terms (lateral_trot_sync, wheel_ff) to a stage-5 fine-tune.
_SPRINT_STAGE = 5

# Phase3 on the EVALUATOR's contact (EVAL_COLLISION: condim-6 wheels with rolling friction, as in
# xmls/dhav1w.xml). Same rewards, obs and actions as the stage-5 Phase3 task, so a stage-5 Phase3
# checkpoint resumes into it (--resume_from). See dhav1w_constants.EVAL_COLLISION.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-EvalContact",
    env_cfg=dhav1w_phase3_eval_contact_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_eval_contact_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Sprint: EvalContact + the speed stack re-weighted for leg propulsion on the evaluator's
# wheels (wheel_brake penalty, gate from 3.0, flight floor, looser exam gates). Resume a Phase3
# checkpoint into it with --resume_from (same obs/actions/actor).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint",
    env_cfg=dhav1w_phase3_sprint_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_sprint_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Sprint2: Sprint + speed-exam hysteresis (demote > 0.70) + stage 8's exploration (entropy
# 0.001, std cap 0.4). Resume the best Sprint checkpoint into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint2",
    env_cfg=dhav1w_phase3_sprint2_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_sprint2_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Course (Run 1): Sprint2 + a terrain-capped target command for every reward, the sprint
# lane on obstacles/stairs too, 2-20 cm obstacles. Resume the best Sprint2 checkpoint into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course",
    env_cfg=dhav1w_phase3_course_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_course_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Turn (Run 3): Course + a lateral-acceleration budget on the target speed (slow to turn),
# turns in the sprint lane, yaw-respecting sprint pay, side pushes. Resume Run 2's best into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn",
    env_cfg=dhav1w_phase3_turn_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_turn_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Robust (Run 4): Turn + 12-riser staircases, a bars column (the course's hurdles), the
# dash lane and its metric, a 3x brake penalty, no bound reward. Resume Run 3's 15800 into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust",
    env_cfg=dhav1w_phase3_robust_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_robust_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3 stage 5d: TG teacher (docs/superpowers/specs/2026-11-07-tg-teacher-design.md). PPO from
# scratch on the 385-d teacher group through the gait-clock trajectory generator (20-d residual);
# sample-mode clock. Independent of XT_STAGE.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Teacher",
    env_cfg=dhav1w_phase3_tg_teacher_env_cfg(),
    play_env_cfg=dhav1w_phase3_tg_teacher_env_cfg(play=True),
    rl_cfg=dhav1w_phase3_tg_teacher_ppo_runner_cfg(),
    runner_cls=Dhav1wTGTeacherRunner,
)

# Phase3 stage 5d: TG STUDENT (spec section 8). The stage-5 env with its stock 16-d action, the gait
# clock pinned to the probe's pick (XT_STUDENT_GAIT="row,f,s,h_s", a cell of the clock library,
# read here at registration), distilled from the TG teacher (|vx_cmd| >= 3.5 m/s) and model_9799
# (below). Checkpoints come from XTERRA_TEACHER_CKPT / XTERRA_LOW_TEACHER_CKPT /
# XTERRA_STUDENT_INIT (see rl/runner.py XTerraDistillationRunner).
def _student_gait_at_import() -> tuple[str, float, float, float]:
    """A bad ``XT_STUDENT_GAIT`` must not break importing the package (every task registers here):
    warn and register the student task with the default; ``Dhav1wTGStudentRunner`` re-parses the
    variable and refuses to start, so a student run cannot silently train the wrong gait."""
    spec = os.environ.get("XT_STUDENT_GAIT", STUDENT_GAIT_DEFAULT)
    try:
        return parse_student_gait(spec)
    except ValueError as e:
        print(f"[xterra] WARNING: XT_STUDENT_GAIT={spec!r} rejected: {e}. The TG-Student task registers "
              f"with the default {STUDENT_GAIT_DEFAULT}; a student run refuses to start until it is fixed.",
              file=sys.stderr)
        return parse_student_gait(STUDENT_GAIT_DEFAULT)


_STUDENT_GAIT = _student_gait_at_import()
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-TG-Student",
    env_cfg=dhav1w_phase3_tg_student_env_cfg(fixed=_STUDENT_GAIT),
    play_env_cfg=dhav1w_phase3_tg_student_env_cfg(play=True, fixed=_STUDENT_GAIT),
    rl_cfg=dhav1w_phase3_tg_student_runner_cfg(),
    runner_cls=Dhav1wTGStudentRunner,
)
