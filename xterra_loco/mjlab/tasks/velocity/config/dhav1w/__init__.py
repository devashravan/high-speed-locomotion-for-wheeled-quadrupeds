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

from mjlab.tasks.registry import register_mjlab_task

from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .phase2_env_cfg import dhav1w_phase2_env_cfg
from .phase3_env_cfg import (
    dhav1w_phase3_env_cfg,
    dhav1w_phase3_teacher_env_cfg,
    phase3_stage,
)
from .rl_cfg import (
    Dhav1wStudentRunner,
    Dhav1wTeacherRunner,
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_phase2_ppo_runner_cfg,
    dhav1w_phase3_ppo_runner_cfg,
    dhav1w_phase3_student_runner_cfg,
    dhav1w_phase3_teacher_ppo_runner_cfg,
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

# Phase3 stage 5c: clock-conditioned TEACHER (stage-5 env + privileged
# "teacher" obs group + gait clock; see phase3_env_cfg.py). Trained with plain
# PPO from a widened model_9799 (scripts/make_teacher_init.py). The energy pass
# (spec section G) sets XT_TEACHER_ENERGY_RELAX=0.5 so half of energy_eff
# survives at speed.
_TEACHER_ENERGY_RELAX = float(os.environ.get("XT_TEACHER_ENERGY_RELAX", "1.0"))
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher",
    env_cfg=dhav1w_phase3_teacher_env_cfg(energy_relax=_TEACHER_ENERGY_RELAX),
    play_env_cfg=dhav1w_phase3_teacher_env_cfg(play=True, energy_relax=_TEACHER_ENERGY_RELAX),
    rl_cfg=dhav1w_phase3_teacher_ppo_runner_cfg(),
    runner_cls=Dhav1wTeacherRunner,
)


def _parse_student_gait(spec: str) -> tuple[str, float, float]:
    """``"gait,freq_hz,swing_duty"`` -> ``(gait, freq, duty)``."""
    gait, freq, duty = (x.strip() for x in spec.split(","))
    return gait, float(freq), float(duty)


# Phase3 stage 5c: STUDENT distilled from the teacher. Same env with the clock
# pinned to the probe's pick (XT_STUDENT_GAIT="gait,freq,duty"); the student is
# the unchanged 360 -> 16 estimator actor. Teacher checkpoint and student init
# come from XTERRA_TEACHER_CKPT / XTERRA_STUDENT_INIT (see rl/runner.py).
_STUDENT_GAIT = _parse_student_gait(os.environ.get("XT_STUDENT_GAIT", "bound,3.5,0.60"))
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Student",
    env_cfg=dhav1w_phase3_teacher_env_cfg(clock_mode="fixed", fixed=_STUDENT_GAIT),
    play_env_cfg=dhav1w_phase3_teacher_env_cfg(play=True, clock_mode="fixed", fixed=_STUDENT_GAIT),
    rl_cfg=dhav1w_phase3_student_runner_cfg(),
    runner_cls=Dhav1wStudentRunner,
)
