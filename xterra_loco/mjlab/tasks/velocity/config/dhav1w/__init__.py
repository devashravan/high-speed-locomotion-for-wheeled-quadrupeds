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
  (wheels locked) trains from scratch, Phase 2 (still locked) warm-starts from
  it, and Phase 3 unlocks the wheels (the stage 2 runner cfg in the same file)
  and warm-starts from Phase 2.
* Split-head ladder: ``xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-PhaseN``,
  its own envs (``base_env_cfg_split_head.py``, ``phaseN_env_cfg_split_head.py``)
  and actor (``split_head_rl_cfg.py``): a leg estimator, a leg head and a wheel
  head, no encoders. Same stages as the split VPIES ladder; registered so
  far: Phase 1 (wheels soft-locked, wheel motor off), from scratch,
  Phase 2 (fixed soft lock, launches from rest), warm-started from Phase 1,
  and Phase 3 (wheels unlocked, stage 2 runner cfg), warm-started from Phase 2.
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
from .phase3_env_cfg_split_vpies import dhav1w_phase3_split_vpies_env_cfg
from .split_vpies_rl_cfg import (
    Dhav1wSplitVpiesRunner,
    dhav1w_split_vpies_softlock_ppo_runner_cfg,
    dhav1w_split_vpies_softlock_warm_ppo_runner_cfg,
    dhav1w_split_vpies_unlocked_ppo_runner_cfg,
)
from .phase1_env_cfg_split_head import dhav1w_phase1_split_head_env_cfg
from .phase2_env_cfg_split_head import dhav1w_phase2_split_head_env_cfg
from .phase3_env_cfg_split_head import dhav1w_phase3_split_head_env_cfg
from .phase4_env_cfg_split_head import dhav1w_phase4_split_head_env_cfg
from .phase4a_env_cfg_split_head import dhav1w_phase4a_split_head_env_cfg
from .phase5_env_cfg_split_head import dhav1w_phase5_split_head_env_cfg
from .split_head_rl_cfg import (
    Dhav1wSplitHeadRunner,
    dhav1w_split_head_softlock_ppo_runner_cfg,
    dhav1w_split_head_softlock_warm_ppo_runner_cfg,
    dhav1w_split_head_unlocked_ppo_runner_cfg,
    dhav1w_split_head_unlocked_warm_ppo_runner_cfg,
)
from .split_head_yaw_bc_rl_cfg import dhav1w_split_head_yaw_bc_ppo_runner_cfg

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
    rl_cfg=dhav1w_split_vpies_softlock_ppo_runner_cfg(wheels_locked=True),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 2: stage 1, wheels still soft-locked (3 N m); posture, heading and
# touchdown fixes. Warm-start from Phase 1.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_softlock_warm_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Phase 3: stage 2, wheels unlocked; the wheels carry the command up to
# 2.75 m/s, the legs the rest (target 6.5 m/s). Warm-start from Phase 2.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitVpies-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_split_vpies_env_cfg(),
    play_env_cfg=dhav1w_phase3_split_vpies_env_cfg(play=True),
    rl_cfg=dhav1w_split_vpies_unlocked_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitVpiesRunner,
)

# Split-head ladder (base_env_cfg_split_head.py, phaseN_env_cfg_split_head.py,
# split_head_rl_cfg.py). Phase 1: stage 1, wheels soft-locked (14 N m ->
# U(1.0, 2.5) per env) with the wheel motor off; from scratch.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase1",
    env_cfg=dhav1w_phase1_split_head_env_cfg(),
    play_env_cfg=dhav1w_phase1_split_head_env_cfg(play=True),
    rl_cfg=dhav1w_split_head_softlock_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitHeadRunner,
)

# Phase 2: the soft lock fixed at U(1.0, 2.5), launches from rest; warm-start
# from Phase 1 (no leg std floor).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase2",
    env_cfg=dhav1w_phase2_split_head_env_cfg(),
    play_env_cfg=dhav1w_phase2_split_head_env_cfg(play=True),
    rl_cfg=dhav1w_split_head_softlock_warm_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitHeadRunner,
)

# Phase 3: stage 2, wheels unlocked; the wheels carry the command up to the
# split speed, the legs add the rest, up to 6.5 m/s. Warm-start from Phase 2.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase3",
    env_cfg=dhav1w_phase3_split_head_env_cfg(),
    play_env_cfg=dhav1w_phase3_split_head_env_cfg(play=True),
    rl_cfg=dhav1w_split_head_unlocked_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitHeadRunner,
)

# Phase 4: yaw over speed (forward scored at <= 3 - |wz|), and on blocks a
# run-up then a slow-down after the first hit. Warm-start from Phase 3 (or an
# earlier Phase 4 run); the donor's wheel std is kept.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase4",
    env_cfg=dhav1w_phase4_split_head_env_cfg(),
    play_env_cfg=dhav1w_phase4_split_head_env_cfg(play=True),
    rl_cfg=dhav1w_split_head_unlocked_warm_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitHeadRunner,
)

# Phase 4a: the yaw drift fix. Phase 4's env, pure behaviour cloning (no PPO
# step) toward the donor fed a yaw-corrected command. Warm-start from Phase 4
# (model_1000); the donor is the teacher.
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase4a",
    env_cfg=dhav1w_phase4a_split_head_env_cfg(),
    play_env_cfg=dhav1w_phase4a_split_head_env_cfg(play=True),
    rl_cfg=dhav1w_split_head_yaw_bc_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitHeadRunner,
)

# Phase 5: robustness. Payload edge lane (10-15 kg, COM at the envelope's
# corners), blocks ceiling 3 m/s after a hit, a longer blocks band, a stricter
# fall gate on uneven and blocks. Warm-start from Phase 4a (model_150).
register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeedSplitHead-Dhav1w-Phase5",
    env_cfg=dhav1w_phase5_split_head_env_cfg(),
    play_env_cfg=dhav1w_phase5_split_head_env_cfg(play=True),
    rl_cfg=dhav1w_split_head_unlocked_warm_ppo_runner_cfg(),
    runner_cls=Dhav1wSplitHeadRunner,
)
