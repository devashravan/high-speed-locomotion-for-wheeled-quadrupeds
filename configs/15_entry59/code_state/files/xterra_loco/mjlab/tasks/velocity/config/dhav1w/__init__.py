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

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .phase2_env_cfg import dhav1w_phase2_env_cfg
from .phase3_course_env_cfg import dhav1w_phase3_course_env_cfg
from .phase3_env_cfg import dhav1w_phase3_env_cfg, phase3_stage
from .phase3_eval_contact_env_cfg import dhav1w_phase3_eval_contact_env_cfg
from .phase3_robust_env_cfg import dhav1w_phase3_robust_env_cfg
from .phase3_safe_env_cfg import dhav1w_phase3_safe_env_cfg
from .phase3_sprint2_env_cfg import dhav1w_phase3_sprint2_env_cfg
from .phase3_sprint2_rl_cfg import dhav1w_phase3_sprint2_ppo_runner_cfg
from .phase3_sprint_env_cfg import dhav1w_phase3_sprint_env_cfg
from .phase3_turn_env_cfg import dhav1w_phase3_turn_env_cfg
from .phase4_track_env_cfg import dhav1w_phase4_track_env_cfg
from .phase4_track2_env_cfg import dhav1w_phase4_track2_env_cfg
from .phase5_env_cfg import dhav1w_phase5_env_cfg
from .phase5_rl_cfg import dhav1w_phase5_ppo_runner_cfg
from .phase6_env_cfg import dhav1w_phase6_env_cfg
from .phase7_env_cfg import dhav1w_phase7_env_cfg, dhav1w_phase7_recovery_env_cfg
from .phase7_rl_cfg import dhav1w_phase7_entry_ppo_runner_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_phase2_ppo_runner_cfg,
    dhav1w_phase3_ppo_runner_cfg,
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

# The EvalContact/Sprint/Sprint2/Course/Turn/Robust family is PINNED to stage 5 (the stage
# model_9799 and every later checkpoint were trained at): phase3_stage() defaults to 8 when
# XT_STAGE is unset, which would silently add stage-6/7/8 terms (lateral_trot_sync, wheel_ff) to a
# stage-5 fine-tune.
_SPRINT_STAGE = 5

# Phase3 on the EVALUATOR's contact (EVAL_COLLISION: condim-6 wheels with rolling friction, as in
# xmls/dhav1w.xml). Same rewards, obs and actions as the stage-5 Phase3 task, so a stage-5 Phase3
# checkpoint resumes into it (--resume_from). See phase3_eval_contact_env_cfg.py.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-EvalContact",
    env_cfg=dhav1w_phase3_eval_contact_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_eval_contact_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Sprint: EvalContact + the speed stack re-weighted for leg propulsion on the evaluator's
# wheels (wheel_brake penalty, gate from 3.0, flight floor, looser exam gates). Resume a Phase3
# checkpoint into it with --resume_from (same obs/actions/actor). See phase3_sprint_env_cfg.py.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint",
    env_cfg=dhav1w_phase3_sprint_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_sprint_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Sprint2: Sprint + speed-exam hysteresis (demote > 0.70) + stage 8's exploration (entropy
# 0.001, std cap 0.4; phase3_sprint2_rl_cfg.py). Resume the best Sprint checkpoint into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint2",
    env_cfg=dhav1w_phase3_sprint2_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_sprint2_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Course: Sprint2 + a terrain-capped target command for every reward, the sprint lane on
# obstacles/stairs too, 2-20 cm obstacles. Resume the best Sprint2 checkpoint into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Course",
    env_cfg=dhav1w_phase3_course_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_course_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Turn: Course + a lateral-acceleration budget on the target speed (slow to turn), turns
# in the sprint lane, yaw-respecting sprint pay, side pushes. Resume the best Course checkpoint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn",
    env_cfg=dhav1w_phase3_turn_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_turn_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Robust: Turn + 12-riser staircases, a bars column (the course's hurdles), the dash lane
# and its metric, a 3x brake penalty, no bound reward. Resume a Turn checkpoint into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Robust",
    env_cfg=dhav1w_phase3_robust_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_robust_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase3-Safe: Robust + self-contact ends the episode, payload at the corners of the +-7 / +14 cm
# COM envelope, xTerra's 2 m drop column. Resume the submitted soup into it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Safe",
    env_cfg=dhav1w_phase3_safe_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase3_safe_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase4-Track: one velocity tracker on the PS terrain (flat, rough and obstacles to 10 cm, slopes
# to 15 deg). No sprint lane, no speed or flight bonus, no stairs / bars / drop; the forward cap
# rises 6 -> 9 m/s while at-cap tracking and fall fraction stay low; wheels keep clear of each
# other. Same obs / actions / actor: warm-start a lineage checkpoint into it (--warm_start).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track",
    env_cfg=dhav1w_phase4_track_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase4_track_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase4-Track2: Phase4-Track + leaving the world is a timeout and not a fall, the front and rear
# wheel of one side are kept apart, obstacles 5-12 cm. Continue a Phase4-Track checkpoint in it
# with --resume_from (terrain levels and speed caps are kept).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Track2",
    env_cfg=dhav1w_phase4_track2_env_cfg(stage=_SPRINT_STAGE),
    play_env_cfg=dhav1w_phase4_track2_env_cfg(play=True, stage=_SPRINT_STAGE),
    rl_cfg=dhav1w_phase3_sprint2_ppo_runner_cfg(stage=_SPRINT_STAGE),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5",
    env_cfg=dhav1w_phase5_env_cfg(),
    play_env_cfg=dhav1w_phase5_env_cfg(play=True),
    rl_cfg=dhav1w_phase5_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

for gait_variant, use_reference in (("Held", True), ("Control", False)):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6{gait_variant}",
        env_cfg=dhav1w_phase6_env_cfg(reference=use_reference),
        play_env_cfg=dhav1w_phase6_env_cfg(play=True),
        rl_cfg=dhav1w_phase5_ppo_runner_cfg(),
        runner_cls=Dhav1wVelocityRunner,
    )

for variant, reference in (("Guided", True), ("Control", False)):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7{variant}",
        env_cfg=dhav1w_phase7_env_cfg(reference=reference),
        play_env_cfg=dhav1w_phase7_env_cfg(play=True),
        rl_cfg=dhav1w_phase5_ppo_runner_cfg(),
        runner_cls=Dhav1wVelocityRunner,
    )

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7Entry",
    env_cfg=dhav1w_phase7_env_cfg(reference=False),
    play_env_cfg=dhav1w_phase7_env_cfg(play=True),
    rl_cfg=dhav1w_phase7_entry_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7Recovery",
    env_cfg=dhav1w_phase7_recovery_env_cfg(),
    play_env_cfg=dhav1w_phase7_recovery_env_cfg(play=True),
    rl_cfg=dhav1w_phase7_entry_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
