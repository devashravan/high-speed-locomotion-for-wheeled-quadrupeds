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
from .rl_cfg import (
    Dhav1wVelocityRunner,
    Dhav1wVpiesRunner,
    dhav1w_phase1_ppo_runner_cfg,
    dhav1w_vpies_ppo_runner_cfg,
)
from .fast_cfg import apply_fast
from .hard_terrain_cfg import apply_hard_terrain
from .speed_curriculum_cfg import apply_tracking_curriculum
from .mid_cfg import apply_mid
from .mid2_cfg import apply_mid2
from .stepping_cfg import apply_stepping
from .v2_cfg import apply_v2
from .vpies_env_cfg import dhav1w_vpies_env_cfg
from .yaw_cfg import apply_yaw

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# VPIES (Ma et al., RA-L 2026): same env/rewards/curriculum as above, VPIES
# actor + PPO. Three ids so the ablations differ only by task id:
#   -VPIES             scaffold on x_t = height scan + wheel contact forces (199)
#   -VPIES-Scan        scaffold on x_t = height scan only (187)
#   -VPIES-NoScaffold  dual encoders + velocity estimator, z = 0 throughout
for _suffix, _scaffold_input, _use_scaffold in (
    ("VPIES", "scan_contacts", True),
    ("VPIES-Scan", "scan", True),
    ("VPIES-NoScaffold", "scan_contacts", False),
):
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-{_suffix}",
        env_cfg=dhav1w_vpies_env_cfg(scaffold_input=_scaffold_input),
        play_env_cfg=dhav1w_vpies_env_cfg(play=True, scaffold_input=_scaffold_input),
        rl_cfg=dhav1w_vpies_ppo_runner_cfg(use_scaffold=_use_scaffold),
        runner_cls=Dhav1wVpiesRunner,
    )

# Tracking speed curriculum (speed_curriculum_cfg.py), opt-in: the same envs and
# networks as Phase1 / VPIES with only the speed + terrain curriculum swapped.
#   -Phase1-SpeedCurr[-Open]  MLP actor
#   -VPIES-SpeedCurr[-Open]   VPIES actor (scan + contacts scaffold)
# -Open also swaps the terrain for the open-ground test mix.
for _open in (False, True):
    _tail = "-Open" if _open else ""
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr{_tail}",
        env_cfg=apply_tracking_curriculum(
            dhav1w_phase1_highspeed_env_cfg(), open_terrain=_open
        ),
        play_env_cfg=apply_tracking_curriculum(
            dhav1w_phase1_highspeed_env_cfg(play=True), play=True, open_terrain=_open
        ),
        rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
        runner_cls=Dhav1wVelocityRunner,
    )
    register_mjlab_task(
        task_id=f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr{_tail}",
        env_cfg=apply_tracking_curriculum(dhav1w_vpies_env_cfg(), open_terrain=_open),
        play_env_cfg=apply_tracking_curriculum(
            dhav1w_vpies_env_cfg(play=True), play=True, open_terrain=_open
        ),
        rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
        runner_cls=Dhav1wVpiesRunner,
    )

# V2 (v2_cfg.py, Batch A): the -SpeedCurr tasks plus the progress clip, the
# flat-only / absolute-error speed decision, fell_over at 70 deg and the yaw
# fix. Same obs/action/network, so a -SpeedCurr checkpoint warm-starts here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2",
    env_cfg=apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg())),
    play_env_cfg=apply_v2(
        apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2",
    env_cfg=apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg())),
    play_env_cfg=apply_v2(
        apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# V2-Hard (hard_terrain_cfg.py, Batch B): V2 plus stepping terrain (curb rings,
# separated blocks; the drop column removed) and the lift / air-dwell rewards.
# Same obs/action/network, so a V2 checkpoint warm-starts here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2-Hard",
    env_cfg=apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg()))),
    play_env_cfg=apply_hard_terrain(
        apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True), play=True),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Hard",
    env_cfg=apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg()))),
    play_env_cfg=apply_hard_terrain(
        apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True),
        play=True,
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# V2-Step (stepping_cfg.py): V2-Hard with 70 % obstacles at 6 -> 14 cm, a
# stronger face-contact lift, body_lift_when_stalled and hop-vs-step metrics.
# Same obs/action/network, so a V2-Hard checkpoint warm-starts here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2-Step",
    env_cfg=apply_stepping(
        apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg())))
    ),
    play_env_cfg=apply_stepping(
        apply_hard_terrain(
            apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True), play=True),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Step",
    env_cfg=apply_stepping(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg())))),
    play_env_cfg=apply_stepping(
        apply_hard_terrain(
            apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# V2-Mid (mid_cfg.py): V2-Hard terrain types with flat 0.35 and 2 -> 14 cm
# obstacles, lift 0.6, a weaker/stricter body lift, a firmer hip-deviation
# penalty and the speed cap starting at 2.0. Same obs/action/network, so a
# V2-Step checkpoint warm-starts here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2-Mid",
    env_cfg=apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg())))),
    play_env_cfg=apply_mid(
        apply_hard_terrain(
            apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True), play=True),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Mid",
    env_cfg=apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg())))),
    play_env_cfg=apply_mid(
        apply_hard_terrain(
            apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# V2-Yaw (yaw_cfg.py, Batch C): V2-Mid plus heading-hold reward, balanced
# turn / straight lanes, ramped yaw commands, a per-direction yaw curriculum,
# speed cap set to 3.0 (raised only with heading held) and vy +-0.3. Same
# obs/action/network and terrain, so a V2-Mid checkpoint RESUMES here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2-Yaw",
    env_cfg=apply_yaw(apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg()))))),
    play_env_cfg=apply_yaw(
        apply_mid(
            apply_hard_terrain(
                apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True), play=True),
                play=True,
            ),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Yaw",
    env_cfg=apply_yaw(apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg()))))),
    play_env_cfg=apply_yaw(
        apply_mid(
            apply_hard_terrain(
                apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True),
                play=True,
            ),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# V2-Mid2 (mid2_cfg.py): V2-Mid with a firmer hip-abduction penalty (-0.5),
# off_direction -1.0 (heading drift / side slip), 240-episode speed exams and
# the speed cap set to 3.0. Same obs/action/network and terrain, so V2-Mid and
# V2-Yaw checkpoints RESUME here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2-Mid2",
    env_cfg=apply_mid2(apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg()))))),
    play_env_cfg=apply_mid2(
        apply_mid(
            apply_hard_terrain(
                apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True), play=True),
                play=True,
            ),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Mid2",
    env_cfg=apply_mid2(apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg()))))),
    play_env_cfg=apply_mid2(
        apply_mid(
            apply_hard_terrain(
                apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True),
                play=True,
            ),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# V2-Fast (fast_cfg.py): V2-Mid2 with wheel friction 0.25-1.5, pushes every
# 5-10 s, 0.1 m/s cap steps, <= 8 % exam falls to raise and lowering on > 20 %
# falls or |err| > 0.50 m/s. Same obs/action/network and terrain, so V2-Mid2
# checkpoints RESUME here.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1-SpeedCurr-V2-Fast",
    env_cfg=apply_fast(
        apply_mid2(apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg())))))
    ),
    play_env_cfg=apply_fast(
        apply_mid2(
            apply_mid(
                apply_hard_terrain(
                    apply_v2(apply_tracking_curriculum(dhav1w_phase1_highspeed_env_cfg(play=True), play=True), play=True),
                    play=True,
                ),
                play=True,
            ),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Fast",
    env_cfg=apply_fast(
        apply_mid2(apply_mid(apply_hard_terrain(apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg())))))
    ),
    play_env_cfg=apply_fast(
        apply_mid2(
            apply_mid(
                apply_hard_terrain(
                    apply_v2(apply_tracking_curriculum(dhav1w_vpies_env_cfg(play=True), play=True), play=True),
                    play=True,
                ),
                play=True,
            ),
            play=True,
        ),
        play=True,
    ),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)
