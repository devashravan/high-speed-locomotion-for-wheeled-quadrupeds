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

# Phase4-M / Phase4-MPen (+ speed stages V65 / V70 / V75): second attempt on the team lead's Track2 model_5500,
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

# Phase4-Fast (+ V65 / V70 / V75): the overnight speed recipe on the team lead's lineage (MPen + Codex's audit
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

# Phase4-Polish: FastV65 + launch profiles (step / ramp / rolling), loaded launch cohort, three bounded
# penalties (onset leg acceleration, launch nosedive, strafe heading). Codex round 37, 23 Nov.
from .phase4_polish_env_cfg import phase4_polish_tasks  # noqa: E402

for _suffix, _env_fn, _rl_fn in phase4_polish_tasks():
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

from .phase4_night56_env_cfg import FLYING_TROT, HALF_BOUND, night56_env_cfg, night56_runner_cfg  # noqa: E402

for _suffix, _onsets, _speed_floor, _terminate_self_contacts, _fixed_ppo_lr in (
    ("Night56", HALF_BOUND, 2.0, True, None),
    ("Night56Dash10", HALF_BOUND, 2.0, True, None),
    ("Night56Dash10Soft", HALF_BOUND, 2.0, False, None),
    ("Night56Trot", FLYING_TROT, 2.0, True, None),
    ("Night56Cap6", HALF_BOUND, 6.0, True, None),
    ("Night56TrotCap6", FLYING_TROT, 6.0, True, None),
    ("Night56TrotCap6SoftContact", FLYING_TROT, 6.0, False, None),
    ("Night56TrotCap6SoftContactFixedLR", FLYING_TROT, 6.0, False, 1e-5),
    ("Night56SoftFull", FLYING_TROT, 2.0, False, None),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{_suffix}",
        env_cfg=night56_env_cfg(
            onsets=_onsets, speed_floor=_speed_floor, terminate_self_contacts=_terminate_self_contacts,
            full_targets=_suffix == "Night56SoftFull",
            nonflat_dash_frac=0.10 if _suffix.startswith("Night56Dash10") else 0.25,
        ),
        play_env_cfg=night56_env_cfg(play=True, onsets=_onsets),
        rl_cfg=night56_runner_cfg(_suffix, fixed_ppo_lr=_fixed_ppo_lr),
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

from .phase4_arm13_env_cfg import arm13_env_cfg, arm13_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm13",
    env_cfg=arm13_env_cfg(),
    play_env_cfg=arm13_env_cfg(play=True),
    rl_cfg=arm13_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm12s1_env_cfg import arm12s1_env_cfg, arm12s1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm12S1",
    env_cfg=arm12s1_env_cfg(),
    play_env_cfg=arm12s1_env_cfg(play=True),
    rl_cfg=arm12s1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm14_env_cfg import arm14_env_cfg, arm14_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm14",
    env_cfg=arm14_env_cfg(),
    play_env_cfg=arm14_env_cfg(play=True),
    rl_cfg=arm14_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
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

from .phase4_arm16_env_cfg import arm16_env_cfg, arm16_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16",
    env_cfg=arm16_env_cfg(),
    play_env_cfg=arm16_env_cfg(play=True),
    rl_cfg=arm16_runner_cfg(),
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

from .phase4_arm17_env_cfg import arm17_env_cfg, arm17_nomargin_env_cfg, arm17_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm17",
    env_cfg=arm17_env_cfg(),
    play_env_cfg=arm17_env_cfg(play=True),
    rl_cfg=arm17_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm17-NoMargin",
    env_cfg=arm17_nomargin_env_cfg(),
    play_env_cfg=arm17_nomargin_env_cfg(play=True),
    rl_cfg=arm17_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm19_env_cfg import arm19_env_cfg, arm19_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm19",
    env_cfg=arm19_env_cfg(),
    play_env_cfg=arm19_env_cfg(play=True),
    rl_cfg=arm19_runner_cfg(),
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

from .phase4_arm20_env_cfg import arm20_env_cfg, arm20_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20",
    env_cfg=arm20_env_cfg(),
    play_env_cfg=arm20_env_cfg(play=True),
    rl_cfg=arm20_runner_cfg(),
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

from .phase4_arm20f_env_cfg import arm20f_env_cfg, arm20f_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20f",
    env_cfg=arm20f_env_cfg(),
    play_env_cfg=arm20f_env_cfg(play=True),
    rl_cfg=arm20f_runner_cfg(),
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

from .phase4_arm20h_env_cfg import arm20h_env_cfg, arm20h_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20h",
    env_cfg=arm20h_env_cfg(),
    play_env_cfg=arm20h_env_cfg(play=True),
    rl_cfg=arm20h_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20hr_env_cfg import arm20hr_env_cfg, arm20hr_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20hR",
    env_cfg=arm20hr_env_cfg(),
    play_env_cfg=arm20hr_env_cfg(play=True),
    rl_cfg=arm20hr_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20j_env_cfg import arm20j_env_cfg, arm20j_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20j",
    env_cfg=arm20j_env_cfg(),
    play_env_cfg=arm20j_env_cfg(play=True),
    rl_cfg=arm20j_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm20j_env_cfg import arm20j_control_env_cfg, arm20j_control_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20jControl",
    env_cfg=arm20j_control_env_cfg(),
    play_env_cfg=arm20j_control_env_cfg(play=True),
    rl_cfg=arm20j_control_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .clean_scratch_env_cfg import clean_scratch_env_cfg, clean_scratch_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-CleanScratch1",
    env_cfg=clean_scratch_env_cfg(),
    play_env_cfg=clean_scratch_env_cfg(play=True),
    rl_cfg=clean_scratch_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm21_env_cfg import arm21_runner_cfg, arm21c_env_cfg, arm21f_env_cfg, arm21l_env_cfg, arm21lf_env_cfg, arm21s_env_cfg, arm21t2_env_cfg, arm21t2b_env_cfg, arm21t2w1c_env_cfg, arm21t2w1d_env_cfg, arm21w2a_env_cfg, arm21w2a_runner_cfg, arm21w3a_runner_cfg, arm21t2c_env_cfg, arm21t_env_cfg, arm21v0_env_cfg, arm21v0r_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21L",
    env_cfg=arm21l_env_cfg(),
    play_env_cfg=arm21l_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21l"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21S",
    env_cfg=arm21s_env_cfg(),
    play_env_cfg=arm21s_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21s"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21F",
    env_cfg=arm21f_env_cfg(),
    play_env_cfg=arm21f_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21f"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21LF",
    env_cfg=arm21lf_env_cfg(),
    play_env_cfg=arm21lf_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21lf"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T",
    env_cfg=arm21t_env_cfg(),
    play_env_cfg=arm21t_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21t"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21V0",
    env_cfg=arm21v0_env_cfg(),
    play_env_cfg=arm21v0_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21v0"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21C",
    env_cfg=arm21c_env_cfg(),
    play_env_cfg=arm21c_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21c"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T2",
    env_cfg=arm21t2_env_cfg(),
    play_env_cfg=arm21t2_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21t2"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T2B",
    env_cfg=arm21t2b_env_cfg(),
    play_env_cfg=arm21t2b_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21t2b"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W1C",
    env_cfg=arm21t2w1c_env_cfg(),
    play_env_cfg=arm21t2w1c_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21w1c"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W1D",
    env_cfg=arm21t2w1d_env_cfg(),
    play_env_cfg=arm21t2w1d_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21w1d"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A",
    env_cfg=arm21w2a_env_cfg(),
    play_env_cfg=arm21w2a_env_cfg(play=True),
    rl_cfg=arm21w2a_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W3A",
    env_cfg=arm21w2a_env_cfg(),
    play_env_cfg=arm21w2a_env_cfg(play=True),
    rl_cfg=arm21w3a_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T2C",
    env_cfg=arm21t2c_env_cfg(),
    play_env_cfg=arm21t2c_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21t2c"),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21V0R",
    env_cfg=arm21v0r_env_cfg(),
    play_env_cfg=arm21v0r_env_cfg(play=True),
    rl_cfg=arm21_runner_cfg("arm21v0r"),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm21y_env_cfg import arm21y0_env_cfg, arm21y1a_env_cfg, arm21y1b_env_cfg, arm21y2a_env_cfg, arm21y2b_env_cfg, arm21y2c_env_cfg, arm21y_runner_cfg, arm21ys_runner_cfg  # noqa: E402

for _name, _fn in (("Y0", arm21y0_env_cfg), ("Y1A", arm21y1a_env_cfg), ("Y1B", arm21y1b_env_cfg), ("Y2A", arm21y2a_env_cfg), ("Y2B", arm21y2b_env_cfg), ("Y2C", arm21y2c_env_cfg)):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21{_name}",
        env_cfg=_fn(),
        play_env_cfg=_fn(play=True),
        rl_cfg=arm21y_runner_cfg(f"arm21{_name.lower()}"),
        runner_cls=Dhav1wVelocityRunner,
    )

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21YS",
    env_cfg=arm21y0_env_cfg(),
    play_env_cfg=arm21y0_env_cfg(play=True),
    rl_cfg=arm21ys_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm21s_env_cfg import arm21s1_env_cfg, arm21s1_runner_cfg, arm21s2_env_cfg, arm21s2_runner_cfg, arm21sx_env_cfg, arm21sx_runner_cfg, arm21r3d_runner_cfg, arm21r3d1_env_cfg, arm21r3d1_runner_cfg, arm21tq1_runner_cfg, arm21tqs_env_cfg, arm21tqw_runner_cfg, arm21tqh_env_cfg, arm21rtpd_runner_cfg, arm21tqf_env_cfg, arm21tqf_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21S1",
    env_cfg=arm21s1_env_cfg(),
    play_env_cfg=arm21s1_env_cfg(play=True),
    rl_cfg=arm21s1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21S2",
    env_cfg=arm21s2_env_cfg(),
    play_env_cfg=arm21s2_env_cfg(play=True),
    rl_cfg=arm21s2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21SX",
    env_cfg=arm21sx_env_cfg(),
    play_env_cfg=arm21sx_env_cfg(play=True),
    rl_cfg=arm21sx_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D",
    env_cfg=arm21s1_env_cfg(),
    play_env_cfg=arm21s1_env_cfg(play=True),
    rl_cfg=arm21r3d_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D0",
    env_cfg=arm21s2_env_cfg(),
    play_env_cfg=arm21s2_env_cfg(play=True),
    rl_cfg=arm21r3d_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D1",
    env_cfg=arm21r3d1_env_cfg(),
    play_env_cfg=arm21r3d1_env_cfg(play=True),
    rl_cfg=arm21r3d1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQ1",
    env_cfg=arm21y0_env_cfg(),
    play_env_cfg=arm21y0_env_cfg(play=True),
    rl_cfg=arm21tq1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQS",
    env_cfg=arm21tqs_env_cfg(),
    play_env_cfg=arm21tqs_env_cfg(play=True),
    rl_cfg=arm21r3d1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQW",
    env_cfg=arm21tqs_env_cfg(),
    play_env_cfg=arm21tqs_env_cfg(play=True),
    rl_cfg=arm21tqw_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQH",
    env_cfg=arm21tqh_env_cfg(),
    play_env_cfg=arm21tqh_env_cfg(play=True),
    rl_cfg=arm21r3d1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21RTPD",
    env_cfg=arm21tqs_env_cfg(),
    play_env_cfg=arm21tqs_env_cfg(play=True),
    rl_cfg=arm21rtpd_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21TQF",
    env_cfg=arm21tqf_env_cfg(),
    play_env_cfg=arm21tqf_env_cfg(play=True),
    rl_cfg=arm21tqf_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

from .phase4_arm21s_env_cfg import arm21a1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjA1",
    env_cfg=arm21s1_env_cfg(),
    play_env_cfg=arm21s1_env_cfg(play=True),
    rl_cfg=arm21a1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21b1_env_cfg, arm21b1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1",
    env_cfg=arm21b1_env_cfg(),
    play_env_cfg=arm21b1_env_cfg(play=True),
    rl_cfg=arm21b1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21b1b_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1b",
    env_cfg=arm21b1b_env_cfg(),
    play_env_cfg=arm21b1b_env_cfg(play=True),
    rl_cfg=arm21b1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21b1c_env_cfg, arm21b1c_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB1c",
    env_cfg=arm21b1c_env_cfg(),
    play_env_cfg=arm21b1c_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21b2_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB2",
    env_cfg=arm21b2_env_cfg(),
    play_env_cfg=arm21b2_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21b2b_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB2b",
    env_cfg=arm21b2b_env_cfg(),
    play_env_cfg=arm21b2b_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21b3_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB3",
    env_cfg=arm21b3_env_cfg(),
    play_env_cfg=arm21b3_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import ObjC1Runner, arm21c1_env_cfg, arm21c1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjC1",
    env_cfg=arm21c1_env_cfg(),
    play_env_cfg=arm21c1_env_cfg(play=True),
    rl_cfg=arm21c1_runner_cfg(),
    runner_cls=ObjC1Runner,
)


from .phase4_arm21s_env_cfg import ObjC2Runner as _ObjC2Runner, arm21c2_env_cfg, arm21c2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjC2",
    env_cfg=arm21c2_env_cfg(),
    play_env_cfg=arm21c2_env_cfg(play=True),
    rl_cfg=arm21c2_runner_cfg(),
    runner_cls=_ObjC2Runner,
)


from .phase4_arm21s_env_cfg import ObjC1Runner as _ObjM1Runner, arm21m1_env_cfg, arm21m1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjM1",
    env_cfg=arm21m1_env_cfg(),
    play_env_cfg=arm21m1_env_cfg(play=True),
    rl_cfg=arm21m1_runner_cfg(),
    runner_cls=_ObjM1Runner,
)


from .phase4_arm21s_env_cfg import arm21d1_env_cfg, arm21d1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD1",
    env_cfg=arm21d1_env_cfg(),
    play_env_cfg=arm21d1_env_cfg(play=True),
    rl_cfg=arm21d1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)


from .phase4_arm21s_env_cfg import arm21d2_env_cfg, arm21d2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2",
    env_cfg=arm21d2_env_cfg(),
    play_env_cfg=arm21d2_env_cfg(play=True),
    rl_cfg=arm21d2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r1 (29 Nov 2026): p2 @2160 retrained under the flipped braking law; plans/rl_ownfast/06_agreed_plan_r1.md
from .phase4_r1_env_cfg import r1_env_cfg, r1_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R1",
    env_cfg=r1_env_cfg(),
    play_env_cfg=r1_env_cfg(play=True),
    rl_cfg=r1_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r2a (30 Nov 2026): stance at zero command + low-speed tracking; plans/rl_ownfast/08_agreed_plan_r2.md
from .phase4_r2_env_cfg import r2a_env_cfg, r2a_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R2a",
    env_cfg=r2a_env_cfg(),
    play_env_cfg=r2a_env_cfg(play=True),
    rl_cfg=r2a_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r2a2 (30 Nov 2026): r2a + low-speed teacher, stance correction, stance-creep episodes; plan 10
from .phase4_r2a2_env_cfg import r2a2_env_cfg, r2a2_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R2a2",
    env_cfg=r2a2_env_cfg(),
    play_env_cfg=r2a2_env_cfg(play=True),
    rl_cfg=r2a2_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast round r3 (30 Nov 2026): stance finish + sprint release arms; plans/rl_ownfast/11_claude_plan_r3.md
from .phase4_r3_env_cfg import r3_env_cfg, r3_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R3",
    env_cfg=r3_env_cfg(),
    play_env_cfg=r3_env_cfg(play=True),
    rl_cfg=r3_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r4s (30 Nov 2026): r3 env + sprint teacher (rear-knee fold, s3a spec) on flat unloaded sprint rows
from .phase4_r3_env_cfg import r4s_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R4s",
    env_cfg=r3_env_cfg(),
    play_env_cfg=r3_env_cfg(play=True),
    rl_cfg=r4s_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r5t (30 Nov 2026): r3 env + delay feature, mid-speed tracking teacher; plans/rl_ownfast/13_*.md
from .phase4_r5_env_cfg import r5_env_cfg, r5t_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R5t",
    env_cfg=r5_env_cfg(),
    play_env_cfg=r5_env_cfg(play=True),
    rl_cfg=r5t_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r6a (30 Nov 2026): lateral cohort + hip-hold and lateral teachers; plans/rl_ownfast/17_*.md
from .phase4_r6_env_cfg import r6_env_cfg, r6a_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R6a",
    env_cfg=r6_env_cfg(),
    play_env_cfg=r6_env_cfg(play=True),
    rl_cfg=r6a_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r6b (30 Nov 2026): r6 env + two slope columns (15 % of envs, 20 -> 30 deg); plans/rl_ownfast/17_*.md
from .phase4_r6b_env_cfg import r6b_env_cfg, r6b_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R6b",
    env_cfg=r6b_env_cfg(),
    play_env_cfg=r6b_env_cfg(play=True),
    rl_cfg=r6b_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r7t (1 Dec 2026): r6 env + per-delay mid-speed teacher on r6a2; plans/rl_ownfast/22_*.md
from .phase4_r7_env_cfg import r7_env_cfg, r7t_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R7t",
    env_cfg=r7_env_cfg(),
    play_env_cfg=r7_env_cfg(play=True),
    rl_cfg=r7t_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r8s (1 Dec 2026): slope speed, commands 3 -> 6 m/s on a per-env curriculum; plans/rl_ownfast/23_*.md
from .phase4_r8_env_cfg import r8_env_cfg, r8s_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R8s",
    env_cfg=r8_env_cfg(),
    play_env_cfg=r8_env_cfg(play=True),
    rl_cfg=r8s_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast r8l (1 Dec 2026): legs on slopes, grade-masked climb / descent rewards (plans/rl_ownfast/28_slope_legs_discussion.md)
from .phase4_r8l_env_cfg import r8l_env_cfg, r8l_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R8l",
    env_cfg=r8l_env_cfg(),
    play_env_cfg=r8l_env_cfg(play=True),
    rl_cfg=r8l_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r9s (1 Dec 2026, night): dash speed, sprint teacher from r7t2 @70; plans/rl_ownfast/29_*.md, 30_*.md
from .phase4_r9_env_cfg import r13_runner_cfg, r14_runner_cfg, r9_env_cfg, r9s_runner_cfg, r9t_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R9s",
    env_cfg=r9_env_cfg(),
    play_env_cfg=r9_env_cfg(play=True),
    rl_cfg=r9s_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R9t",
    env_cfg=r9_env_cfg(),
    play_env_cfg=r9_env_cfg(play=True),
    rl_cfg=r9t_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r13 (1 Dec 2026, night): r9t + extra weight on the rows where the sprint teacher is active; plan 35
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R13",
    env_cfg=r9_env_cfg(),
    play_env_cfg=r9_env_cfg(play=True),
    rl_cfg=r13_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r14 (2 Dec 2026): per-delay top-speed teacher above command 6.0, r5 band ended at 6.0; plan 36
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R14",
    env_cfg=r9_env_cfg(),
    play_env_cfg=r9_env_cfg(play=True),
    rl_cfg=r14_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# rl_ownfast stage r10 (1 Dec 2026): football-ground field cohort + turf sprint teacher; plans/rl_ownfast/31_*, 33_*
from .phase4_r10_env_cfg import r10_env_cfg, r10_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R10",
    env_cfg=r10_env_cfg(),
    play_env_cfg=r10_env_cfg(play=True),
    rl_cfg=r10_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# plan 39 W1 (3 Dec 2026): m22 @5342 on the organisers' 33-35 rad/s wheel (ramped wheel plant, m22's own task and copy
# loss); plans/rl_ownfast/39_agreed.md, stage file scripts/rl_ownfast/w33.env
from .phase4_w33_env_cfg import w33_env_cfg, w33_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-W33",
    env_cfg=w33_env_cfg(),
    play_env_cfg=w33_env_cfg(play=True),
    rl_cfg=w33_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# plan 39 R33 (4 Dec 2026): r14d @89 on the 33-35 rad/s wheel (wheel_plant at the endpoint, r14d's trainer); launcher
# scripts/rl_ownfast/r33_train.sh
from .phase4_r33_env_cfg import r33_env_cfg, r33_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R33",
    env_cfg=r33_env_cfg(),
    play_env_cfg=r33_env_cfg(play=True),
    rl_cfg=r33_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# plan 43 (5 Dec 2026): next stage on the best d1b checkpoint (phase4_r43_env_cfg.py, rl/r43_bc.py); launcher
# scripts/rl_ownfast/r43_train.sh
from .phase4_r43_env_cfg import r43_env_cfg, r43_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R43",
    env_cfg=r43_env_cfg(),
    play_env_cfg=r43_env_cfg(play=True),
    rl_cfg=r43_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Tiger (6 Dec 2026): m36b @6997 + the corner-payload fix on the plan 41 / 42 route (Phase4-W33 + side / corner loads,
# pushes at the loaded side, level under load, copy released on side-loaded rows). Launcher scripts/rl_ownfast/tiger_train.sh
from .phase4_tiger_env_cfg import tiger_env_cfg, tiger_runner_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Tiger",
    env_cfg=tiger_env_cfg(),
    play_env_cfg=tiger_env_cfg(play=True),
    rl_cfg=tiger_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
