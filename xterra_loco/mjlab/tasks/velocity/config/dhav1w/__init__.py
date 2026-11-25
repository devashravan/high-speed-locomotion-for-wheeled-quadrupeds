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

# Phase4-Deploy / Phase4-DeploySpeed: Track2 on both leg motor laws (linear + the judge's measured
# dyno curve), latched any-contact, exact 10 kg cases; Speed adds 5.5-7.5 dashes and 8-8.5 probes.
# Warm start Track2 model_5500. Claude + Codex, 23 Nov.
from .phase4_deploy_env_cfg import (  # noqa: E402
    dhav1w_phase4_deploy_env_cfg,
    dhav1w_phase4_deploy_ppo_runner_cfg,
    dhav1w_phase4_deploy_speed_env_cfg,
    dhav1w_phase4_deploy_speed_ppo_runner_cfg,
)

for _suffix, _env_fn, _rl_fn in (
    ("Deploy", dhav1w_phase4_deploy_env_cfg, dhav1w_phase4_deploy_ppo_runner_cfg),
    ("DeploySpeed", dhav1w_phase4_deploy_speed_env_cfg, dhav1w_phase4_deploy_speed_ppo_runner_cfg),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

# Phase4-M / Phase4-MPen (+ speed stages V65 / V70 / V75): second attempt on Soumil's Track2 model_5500,
# both leg motor laws; MPen turns limb contacts into a per-step penalty. Claude + Codex, round 9, 23 Nov.
from .phase4_motor_env_cfg import phase4_motor_tasks  # noqa: E402

for _suffix, _env_fn, _rl_fn in phase4_motor_tasks():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

# Phase4-Fast (+ V65 / V70 / V75): the overnight speed recipe on Soumil's lineage (MPen + Codex's audit
# fixes + motor operating region + touchdown rim match). Claude + Codex, 23 Nov.
from .phase4_fast_env_cfg import phase4_fast_tasks  # noqa: E402

for _suffix, _env_fn, _rl_fn in phase4_fast_tasks():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

# Phase4-Stab: the FastV65 speed recipe on the PS envelope (terrain rows spread from update 0, flat
# bordered by obstacles and rough, dashes aimed into them, PS payload on half the resets).
# Claude + Codex round 20, 23 Nov. Warm start own2 FastV65 checkpoint 200.
from .phase4_stab_env_cfg import phase4_stab_tasks  # noqa: E402

for _suffix, _env_fn, _rl_fn in phase4_stab_tasks():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

# Phase4-Stab6: Stab5 + sprint rehearsal (+ optional reference anchor). Claude + Codex round 32, 23 Nov.
from .phase4_stab_env_cfg import phase4_stab6_tasks  # noqa: E402

for _suffix, _env_fn, _rl_fn in phase4_stab6_tasks():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

# Phase4-MeasFast / MeasStab2: the FastV65 and Stab2 envs on the measured leg law only (controls of the gait
# runs). Claude + Codex rounds 40-42, 23 Nov.
from .phase4_gait_env_cfg import (  # noqa: E402
    phase4_cruise_tasks,
    phase4_diag_tasks,
    phase4_gait_sweep_tasks,
    phase4_gait_tasks,
    phase4_meas_tasks,
)

for _suffix, _env_fn, _rl_fn in (phase4_meas_tasks() + phase4_gait_tasks() + phase4_gait_sweep_tasks() + phase4_diag_tasks()
                                  + phase4_cruise_tasks()):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

# Phase4-Stab7: Stab2 + sprint rehearsal + loaded pitch-rate penalty, measured law on 80 %. Codex round 35, 23 Nov.
from .phase4_stab_env_cfg import phase4_stab7_tasks  # noqa: E402

for _suffix, _env_fn, _rl_fn in phase4_stab7_tasks():
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=_env_fn(),
        play_env_cfg=_env_fn(play=True),
        rl_cfg=_rl_fn(),
        runner_cls=Dhav1wVelocityRunner,
    )

from .phase4_arm8_env_cfg import arm8_env_cfg, arm8_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm8",
    env_cfg=arm8_env_cfg(),
    play_env_cfg=arm8_env_cfg(play=True),
    rl_cfg=arm8_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm9_env_cfg import arm9_env_cfg, arm9_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm9",
    env_cfg=arm9_env_cfg(),
    play_env_cfg=arm9_env_cfg(play=True),
    rl_cfg=arm9_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm9A3",
    env_cfg=arm9_env_cfg(),
    play_env_cfg=arm9_env_cfg(play=True),
    rl_cfg=arm9_runner_cfg(anchor_epochs=3),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm10_env_cfg import arm10_env_cfg, arm10_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm10",
    env_cfg=arm10_env_cfg(),
    play_env_cfg=arm10_env_cfg(play=True),
    rl_cfg=arm10_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm11_env_cfg import arm11_env_cfg, arm11_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm11",
    env_cfg=arm11_env_cfg(),
    play_env_cfg=arm11_env_cfg(play=True),
    rl_cfg=arm11_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm12_env_cfg import Arm12Runner, arm12_env_cfg, arm12_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12",
    env_cfg=arm12_env_cfg(),
    play_env_cfg=arm12_env_cfg(play=True),
    rl_cfg=arm12_runner_cfg(),
    runner_cls=Arm12Runner,
)

from .phase4_arm15_env_cfg import arm15_env_cfg, arm15_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15",
    env_cfg=arm15_env_cfg(),
    play_env_cfg=arm15_env_cfg(play=True),
    rl_cfg=arm15_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm15_env_cfg import arm15b_env_cfg, arm15b_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15b",
    env_cfg=arm15b_env_cfg(),
    play_env_cfg=arm15b_env_cfg(play=True),
    rl_cfg=arm15b_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm15_env_cfg import arm15c_env_cfg, arm15c_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15c",
    env_cfg=arm15c_env_cfg(),
    play_env_cfg=arm15c_env_cfg(play=True),
    rl_cfg=arm15c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm15_env_cfg import arm15c2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm15c2",
    env_cfg=arm15c_env_cfg(),
    play_env_cfg=arm15c_env_cfg(play=True),
    rl_cfg=arm15c2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm16b_env_cfg import arm16b_env_cfg, arm16b_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16b",
    env_cfg=arm16b_env_cfg(),
    play_env_cfg=arm16b_env_cfg(play=True),
    rl_cfg=arm16b_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20a_env_cfg import arm20a_env_cfg, arm20a_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a",
    env_cfg=arm20a_env_cfg(),
    play_env_cfg=arm20a_env_cfg(play=True),
    rl_cfg=arm20a_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20a_env_cfg import arm20a2_env_cfg, arm20a2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a2",
    env_cfg=arm20a2_env_cfg(),
    play_env_cfg=arm20a2_env_cfg(play=True),
    rl_cfg=arm20a2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20a_env_cfg import arm20a3_env_cfg, arm20a3_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20a3",
    env_cfg=arm20a3_env_cfg(),
    play_env_cfg=arm20a3_env_cfg(play=True),
    rl_cfg=arm20a3_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20a_env_cfg import arm20b_env_cfg, arm20b_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20b",
    env_cfg=arm20b_env_cfg(),
    play_env_cfg=arm20b_env_cfg(play=True),
    rl_cfg=arm20b_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20a_env_cfg import arm20c_env_cfg, arm20c_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20c",
    env_cfg=arm20c_env_cfg(),
    play_env_cfg=arm20c_env_cfg(play=True),
    rl_cfg=arm20c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20a_env_cfg import arm20d_env_cfg, arm20d_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d",
    env_cfg=arm20d_env_cfg(),
    play_env_cfg=arm20d_env_cfg(play=True),
    rl_cfg=arm20d_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20e_env_cfg import arm20e_env_cfg, arm20e_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20e",
    env_cfg=arm20e_env_cfg(),
    play_env_cfg=arm20e_env_cfg(play=True),
    rl_cfg=arm20e_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20g_env_cfg import arm20g_env_cfg, arm20g_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g",
    env_cfg=arm20g_env_cfg(),
    play_env_cfg=arm20g_env_cfg(play=True),
    rl_cfg=arm20g_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Phase4-Arm21W2A (25 Nov): velocity tracking by command-relabelled distillation of Arm20g @395.
from .phase4_arm21_env_cfg import arm21w2a_env_cfg, arm21w2a_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A",
    env_cfg=arm21w2a_env_cfg(),
    play_env_cfg=arm21w2a_env_cfg(play=True),
    rl_cfg=arm21w2a_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
