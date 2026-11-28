"""Register the xTerra DHAV-1W (wheeled) velocity tasks.

* ``xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1``: xTerra's starter task,
  phase1's recipe on the high-speed terrain (``phase1_highspeed_env_cfg.py``),
  stock PPO on a plain MLP (``rl_cfg.py``).
* Team 4389 phase ladder: ``xTerra-Mjlab-Velocity-HighSpeed4389<Arch>-Dhav1w-PhaseN``,
  one env per phase (``base_env_cfg_4389.py``, ``phaseN_env_cfg_4389.py``),
  each run with every architecture: plain MLP (no ``<Arch>``), ``Vpies``
  (``vpies_rl_cfg.py``) and ``VelocityEstimator``
  (``velocity_estimator_rl_cfg.py``). The env is the same for all three
  except the actor history, which VPIES sets to its model's ``history_long``.
* Wheel feed-forward VPIES ladder: ``xTerra-Mjlab-Velocity-HighSpeedWffVpies-Dhav1w-PhaseN``,
  its own envs (``base_env_cfg_wff_vpies.py``, ``phaseN_env_cfg_wff_vpies.py``)
  and actor (``wheel_ff_vpies_rl_cfg.py``); Phase 1 trains from scratch,
  each later phase warm-starts from the one before (Phase 4: Phase 3's speed under payload and pushes).
* Split-head VPIES ladder: ``xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-PhaseN``,
  its own envs (``base_env_cfg_split_vpies.py``, ``phaseN_env_cfg_split_vpies.py``)
  and actor (``split_vpies_rl_cfg.py``): a leg head and a wheel head. Phase 1
  (wheels locked) trains from scratch; Phase 2 unlocks the wheels
  (``split_vpies_unlocked_rl_cfg.py``) and warm-starts from it.
"""

from mjlab.tasks.registry import register_mjlab_task

from .base_env_cfg_4389 import with_actor_history
from .phase1_env_cfg_4389 import dhav1w_phase1_4389_env_cfg
from .phase2_env_cfg_4389 import dhav1w_phase2_4389_env_cfg
from .phase3_env_cfg_4389 import dhav1w_phase3_4389_env_cfg
from .phase1_highspeed_env_cfg import dhav1w_phase1_highspeed_env_cfg
from .rl_cfg import (
    Dhav1wVelocityRunner,
    dhav1w_phase1_ppo_runner_cfg,
)
from .vpies_rl_cfg import Dhav1wVpiesRunner, dhav1w_vpies_ppo_runner_cfg
from .velocity_estimator_rl_cfg import (
    Dhav1wVelocityEstimatorRunner,
    dhav1w_velocity_estimator_ppo_runner_cfg,
)
from .phase1_env_cfg_wff_vpies import dhav1w_phase1_wff_vpies_env_cfg
from .phase2_env_cfg_wff_vpies import dhav1w_phase2_wff_vpies_env_cfg
from .phase3_env_cfg_wff_vpies import dhav1w_phase3_wff_vpies_env_cfg
from .phase4_env_cfg_wff_vpies import dhav1w_phase4_wff_vpies_env_cfg
from .wheel_ff_vpies_rl_cfg import dhav1w_wheel_ff_vpies_ppo_runner_cfg
from .phase1_env_cfg_split_vpies import dhav1w_phase1_split_vpies_env_cfg
from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg
from .split_vpies_rl_cfg import Dhav1wSplitVpiesRunner, dhav1w_split_vpies_ppo_runner_cfg
from .split_vpies_unlocked_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_stroke import dhav1w_phase2_split_vpies_stroke_env_cfg
from .split_vpies_stroke_rl_cfg import dhav1w_split_vpies_stroke_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_stroke2 import dhav1w_phase2_split_vpies_stroke2_env_cfg
from .split_vpies_stroke2_rl_cfg import dhav1w_split_vpies_stroke2_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_sweep import dhav1w_phase2_split_vpies_sweep_env_cfg
from .split_vpies_sweep_rl_cfg import dhav1w_split_vpies_sweep_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_launch import dhav1w_phase2_split_vpies_launch_env_cfg
from .split_vpies_launch_rl_cfg import dhav1w_split_vpies_launch_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_cadence import dhav1w_phase2_split_vpies_cadence_env_cfg
from .split_vpies_cadence_rl_cfg import dhav1w_split_vpies_cadence_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_legwork import dhav1w_phase2_split_vpies_legwork_env_cfg
from .split_vpies_legwork_rl_cfg import dhav1w_split_vpies_legwork_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_wheelroom import dhav1w_phase2_split_vpies_wheelroom_env_cfg
from .split_vpies_wheelroom_rl_cfg import dhav1w_split_vpies_wheelroom_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_landing import dhav1w_phase2_split_vpies_landing_env_cfg
from .split_vpies_landing_rl_cfg import dhav1w_split_vpies_landing_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_landing_settle import dhav1w_phase2_split_vpies_landing_settle_env_cfg
from .split_vpies_landing_settle_rl_cfg import dhav1w_split_vpies_landing_settle_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_landing_hold import dhav1w_phase2_split_vpies_landing_hold_env_cfg
from .split_vpies_landing_hold_rl_cfg import dhav1w_split_vpies_landing_hold_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_stride import dhav1w_phase2_split_vpies_stride_env_cfg
from .split_vpies_stride_rl_cfg import dhav1w_split_vpies_stride_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_sprint import dhav1w_phase2_split_vpies_sprint_env_cfg
from .split_vpies_sprint_rl_cfg import dhav1w_split_vpies_sprint_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_rear_stroke import dhav1w_phase2_split_vpies_rear_stroke_env_cfg
from .split_vpies_rear_stroke_rl_cfg import dhav1w_split_vpies_rear_stroke_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain import dhav1w_phase2_split_vpies_terrain_env_cfg
from .split_vpies_terrain_rl_cfg import dhav1w_split_vpies_terrain_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_relaxed import dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg
from .split_vpies_terrain_relaxed_rl_cfg import dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_safe import dhav1w_phase2_split_vpies_terrain_safe_env_cfg
from .split_vpies_terrain_safe_rl_cfg import dhav1w_split_vpies_terrain_safe_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_smooth import dhav1w_phase2_split_vpies_terrain_smooth_env_cfg
from .split_vpies_terrain_smooth_rl_cfg import dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_clean import dhav1w_phase2_split_vpies_terrain_clean_env_cfg
from .split_vpies_terrain_clean_rl_cfg import dhav1w_split_vpies_terrain_clean_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_lean import dhav1w_phase2_split_vpies_terrain_lean_env_cfg
from .split_vpies_terrain_lean_rl_cfg import dhav1w_split_vpies_terrain_lean_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_yaw import dhav1w_phase2_split_vpies_terrain_yaw_env_cfg
from .split_vpies_terrain_yaw_rl_cfg import dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_turn import dhav1w_phase2_split_vpies_terrain_turn_env_cfg
from .split_vpies_terrain_turn_rl_cfg import dhav1w_split_vpies_terrain_turn_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_gate import dhav1w_phase2_split_vpies_terrain_gate_env_cfg
from .split_vpies_terrain_gate_rl_cfg import dhav1w_split_vpies_terrain_gate_ppo_runner_cfg
from .phase2_env_cfg_split_vpies_terrain_steady import dhav1w_phase2_split_vpies_terrain_steady_env_cfg
from .split_vpies_terrain_steady_rl_cfg import dhav1w_split_vpies_terrain_steady_ppo_runner_cfg

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_highspeed_env_cfg(),
    play_env_cfg=dhav1w_phase1_highspeed_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)

# Team 4389 phase ladder (base_env_cfg_4389.py, phaseN_env_cfg_4389.py): one env
# per phase, run with each architecture; each phase warm-starts from the one
# before. Only the actor history differs between architectures (50 for VPIES).
# VPIES's model checks that the actor width is frame x history_long, so the
# env's history is read from the model cfg rather than repeated here.
_VPIES_HISTORY = dhav1w_vpies_ppo_runner_cfg().actor.history_long

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_4389_env_cfg(),
    play_env_cfg=dhav1w_phase1_4389_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389Vpies-Dhav1w-Phase1",
    env_cfg=with_actor_history(dhav1w_phase1_4389_env_cfg(), _VPIES_HISTORY),
    play_env_cfg=with_actor_history(dhav1w_phase1_4389_env_cfg(play=True), _VPIES_HISTORY),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389VelocityEstimator-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_4389_env_cfg(),
    play_env_cfg=dhav1w_phase1_4389_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# VPIES PPO from Phase 2 on (warm starts): lower entropy and std cap, and lr
# 1e-4 for the fresh Adam (vpies_rl_cfg.py). Phase 1 uses the builder defaults.
_VPIES_WARM_PPO = dict(entropy_coef=0.003, std_cap=0.5, init_std=0.5, learning_rate=1.0e-4)

# Phase 2: Phase 1 + DR and pushes; warm-start each from its Phase 1 run.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_4389_env_cfg(),
    play_env_cfg=dhav1w_phase2_4389_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389Vpies-Dhav1w-Phase2",
    env_cfg=with_actor_history(dhav1w_phase2_4389_env_cfg(), _VPIES_HISTORY),
    play_env_cfg=with_actor_history(dhav1w_phase2_4389_env_cfg(play=True), _VPIES_HISTORY),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(**_VPIES_WARM_PPO),
    runner_cls=Dhav1wVpiesRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389VelocityEstimator-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_4389_env_cfg(),
    play_env_cfg=dhav1w_phase2_4389_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Phase 3: Phase 2 + box blocks and riser stepping; warm-start each from its Phase 2 run.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_4389_env_cfg(),
    play_env_cfg=dhav1w_phase3_4389_env_cfg(play=True),
    rl_cfg=dhav1w_phase1_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389Vpies-Dhav1w-Phase3",
    env_cfg=with_actor_history(dhav1w_phase3_4389_env_cfg(), _VPIES_HISTORY),
    play_env_cfg=with_actor_history(dhav1w_phase3_4389_env_cfg(play=True), _VPIES_HISTORY),
    rl_cfg=dhav1w_vpies_ppo_runner_cfg(**_VPIES_WARM_PPO),
    runner_cls=Dhav1wVpiesRunner,
)
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed4389VelocityEstimator-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_4389_env_cfg(),
    play_env_cfg=dhav1w_phase3_4389_env_cfg(play=True),
    rl_cfg=dhav1w_velocity_estimator_ppo_runner_cfg(),
    runner_cls=Dhav1wVelocityEstimatorRunner,
)

# Wheel feed-forward VPIES ladder (base_env_cfg_wff_vpies.py,
# phaseN_env_cfg_wff_vpies.py, wheel_ff_vpies_rl_cfg.py). Phase 1 trains from
# scratch (VPIES's Phase 1 PPO defaults); later phases warm-start from it.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedWffVpies-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_wff_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase1_wff_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_wheel_ff_vpies_ppo_runner_cfg(),
    runner_cls=Dhav1wVpiesRunner,
)

# From Phase 2 on (warm starts): the 4389 ladder's warm-start PPO settings.
_WFF_VPIES_WARM_PPO = dict(entropy_coef=0.003, std_cap=0.5, init_std=0.5, learning_rate=1.0e-4)

# Phase 2: Phase 1 + box blocks and riser stepping; warm-start from a Phase 1 run.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedWffVpies-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_wff_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase2_wff_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_wheel_ff_vpies_ppo_runner_cfg(**_WFF_VPIES_WARM_PPO),
    runner_cls=Dhav1wVpiesRunner,
)

# Phase 3: Phase 2 + the leg-assisted skating stroke past the rolling limit;
# warm-start from a Phase 2 run.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedWffVpies-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_wff_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase3_wff_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_wheel_ff_vpies_ppo_runner_cfg(**_WFF_VPIES_WARM_PPO),
    runner_cls=Dhav1wVpiesRunner,
)

# Phase 4: Phase 3 + a 0-25 kg payload on top (COM +-8 / +16 cm) and 150-300 N pushes;
# warm-start from a Phase 3 run.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedWffVpies-Dhav1w-Phase4",
    env_cfg=dhav1w_phase4_wff_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase4_wff_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_wheel_ff_vpies_ppo_runner_cfg(**_WFF_VPIES_WARM_PPO),
    runner_cls=Dhav1wVpiesRunner,
)

# Split-head VPIES ladder (base_env_cfg_split_vpies.py,
# phaseN_env_cfg_split_vpies.py, split_vpies_rl_cfg.py). Phase 1: stage 1,
# wheels locked, legs learn a trot; from scratch with the stage 1 PPO defaults.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_split_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase1_split_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_ppo_runner_cfg(wheels_locked=True),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2: stage 2, wheels unlocked; the wheels carry the command up to
# 2.75 m/s, the legs the rest (target 6.5 m/s). Warm-start from Phase 1.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_unlocked_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "stroke": Phase 2 with a longer, thigh-driven stroke, more ground
# contact (speed-scaled duty floor), CaT on calf speed and wheel gap, and
# no braking landings. Warm-start from a Phase 2 checkpoint.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesStroke-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_stroke_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_stroke_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_stroke_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "stroke 2": the stroke stage with the duty floor's bounce exploit
# closed (30 ms contact rule, bounce penalty), the legs' stroke paid directly,
# and less exploration noise. Warm-start from the stroke run's model_2400.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesStroke2-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_stroke2_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_stroke2_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_stroke2_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "sweep" (Exp A3): Phase 2's trot with the stroke stage's wheel-side
# fixes (rim match, braking slip, CaT wheel gap), Phase 2's flight pay, no
# calf-speed CaT or duty floor, and the stroke paid per stance. Warm-start
# from Phase 2 model_1500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesSweep-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_sweep_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_sweep_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_sweep_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "launch" (Exp A4): Phase 2 with its speed caps kept (start near the
# donor's), the stroke paid per stance (braking check net of rolling
# friction), a 5 cm flat swing and a faster pickup after a speed-up command.
# Warm-start from Phase 2 model_1500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesLaunch-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_launch_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_launch_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_launch_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "cadence" (Exp A5): A4 with a lighter swing near top speed (4 cm
# flat lift, 0.16 s air cap, phased in from 4.5 to 5.5 m/s), the stroke window
# where the legs stroke, the rear knees off their extension stop and a CaT
# wheel-gap guard. Warm-start from A4 model_300.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesCadence-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_cadence_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_cadence_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_cadence_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "legwork" (Exp A6): A4 with the swing's thigh braking priced
# (swing_negative_work) and a soft rear knee stop guard. Warm-start from A4
# model_300.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesLegwork-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_legwork_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_legwork_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_legwork_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "wheel room" (Exp A7): A6 with the wheel target soft limit moved up
# 2 rad/s (knee / max 38 / 40 -> 40 / 42) and the curriculum starting at the
# resumed run's caps. Warm-start from A6 resume model_1100.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesWheelroom-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_wheelroom_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_wheelroom_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_wheelroom_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "landing" (Exp A8): A7 plus penalties on how the front legs land
# and swing (net stance braking, knee straightening against a braking thigh)
# with a guard for each way around them, motor-region and self-clearance
# guards, curriculum at model_200's caps. Rewards only; A7 actor. Warm-start
# from A7 model_200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesLanding-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_landing_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_landing_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_landing_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "landing, steady-state cap" (Exp A8b): A8 with the speed cap judged
# on steady running (band settle 1.0 -> 2.5 s; launch falls still counted) and
# the flat cap starting at 5.8. Warm-start from A7 model_200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesLandingSettle-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_landing_settle_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_landing_settle_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_landing_settle_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "landing, cap holds" (Exp A8c): A8b with the speed cap lowered when
# the robot cannot hold it (demote_err 0.20 -> 0.12) and the flat cap starting
# at 6.0. Warm-start from A8b model_500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesLandingHold-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_landing_hold_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_landing_hold_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_landing_hold_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "stride" (Exp A9): A8c with a wider paid stroke window (front
# -12..+16, rear -26..+2 cm), the front landing cap at 15 cm, a 7.0 m/s flat
# ceiling and a floor under each certified cap (flat 5.5, uneven 4.8).
# Warm-start from A8b model_500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesStride-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_stride_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_stride_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_stride_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "sprint" (Exp A10): A8c with sprint_speed (+2, commands >= 5 m/s),
# effort penalties halved on sprint commands, the front landing cap at 15 cm,
# a 7.0 m/s flat ceiling, flat start 5.8 and a cap floor (flat 5.5, uneven
# 4.8). Warm-start from A8b model_500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesSprint-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_sprint_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_sprint_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_sprint_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "rear stroke" (Exp A11): A10 with the rear stroke window 3 cm further
# back, wheel_retouch (one touch per stride), diagonal_stance_match (rear ground
# time = its diagonal front's), front thigh back stop at A8b's range and the
# landing penalties back to full strength. Warm-start from A10 model_200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesRearStroke-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_rear_stroke_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_rear_stroke_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_rear_stroke_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain" (Exp B1): A10 on rough ground. One forward cap per tile
# (speed and terrain level rise together, all terrain columns up to 6.5 m/s),
# a potholes column, terrain_fall (a fall costs more on harder tiles),
# command_overspeed_avg, a slow-command lane, front_swing_abduction, flat cap
# 5.0 -> 6.5. Warm-start from A10 model_200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrain-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, relaxed" (Exp B1b): B1 with forward-speed pay halved on
# rough tiles and in clear turns (|wz| > 0.5), turns up to 4.5 m/s^2, terrain
# rows promoted on survival and started where B1 stood at ~300, obstacles at
# <= 10 cm over the whole run, flat ceiling 6.4, action-std cap 0.4.
# Warm-start from B1 model_300.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainRelaxed-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, safe rows" (Exp B1c): B1b with a fall limit per terrain
# row: move up only if this row and the next have <= 5 % falls, move down from
# a row with > 15 % falls. Warm-start from B1 model_300.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainSafe-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_safe_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_safe_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_safe_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, smooth" (Exp B2): B1c with roll_attitude, track_bias
# (yaw / lateral drift), front_hip_splay, 2x leg smoothing and ang_vel_xy on
# terrain tiles only, forward pay on terrain x 0.3. Warm-start from B1c model_600.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainSmooth-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_smooth_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_smooth_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, clean" (Exp B3): B2's recipe restarted from the flat sprint
# policy, forward pay x0.3 and terrain-only smoothing inside the rough zone
# only (flat decks of obstacle tiles at full pay), forward pay halved from
# |cmd wz| > 0.2, start rows 0. Warm-start from A10 model_200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainClean-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_clean_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_clean_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_clean_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, lean flat" (Exp B3b): B3 with the flat column cut to 15 %
# of the envs (uneven 30 %, blocks / hurdles 17.5 %). Warm-start from A10
# model_200.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainLean-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_lean_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_lean_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_lean_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, yaw" (Exp B3c): B3 with turns at speed paid properly:
# turn cap 6 m/s^2, heading envs 30 %, forward pay x clip(2 / |vx wz|, 0.25, 1)
# in turns, extra yaw pay ramped in over 2 -> 4 m/s, overspeed_avg -4, start
# rows from B3 at 500. Warm-start from B3 v2 model_500.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainYaw-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, turn ladder" (Exp B3d): B3c with a turn-ladder lane (hard
# turns at a forward command that rises 2.5 -> 6 m/s while yaw is tracked),
# no sprint / launch bonus in hard turns, start rows from B3c at 100.
# Warm-start from B3c model_100.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainTurn-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_turn_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_turn_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_turn_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, yaw gate" (Exp B3e): B3d with forward pay in hard turns
# (|vx wz| > 2 m/s^2) x exp(-(wz error / 0.3 |cmd wz|)^2), turn ladder 15 %
# from 3.0 m/s with a 40 / 60 % yaw bar, B3c's start rows. Warm-start from
# B3c model_100.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainGate-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_gate_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_gate_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_gate_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2 "terrain, steady" (Exp B3g): B3c with self-contact charged from 1 N
# (weight -2), forward pay on rough ground x max(0.3, steadiness of the trunk
# from tilt and roll / pitch rate), flat cap floor 6.0. Warm-start from B3c
# model_100.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpiesTerrainSteady-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_terrain_steady_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_terrain_steady_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_terrain_steady_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)
