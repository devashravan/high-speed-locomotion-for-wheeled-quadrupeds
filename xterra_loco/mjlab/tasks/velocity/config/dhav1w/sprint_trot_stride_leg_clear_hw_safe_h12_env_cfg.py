"""SprintTrotStrideLegClearHwSafe: LegClear (model_35900's own task) with the
hardware limits the sim2sim evaluator FAILs 35900 on priced so they bind.
Resumes LegClear model_35900 (the submission). Only rewards change.

Evidence (model_35900, flat, straight, no payload):

- sim2sim evaluator (``eval_hybrid_dhav1w.py`` at 5.5 / 6.0 m/s,
  runs/topspeed_check/L35900): FAIL joint-limit margin (RL calf 74 mrad past
  its straight hard stop, -0.86 rad), FAIL joint speed (RL calf 10.3 rad/s =
  108 % of its 9.52 rad/s no-load speed), FAIL actuator saturation (RL wheel on
  its torque-speed bound 85-93 % of the run), WARN RL thigh at 100 % of 40 N.m.
- the training sim shows the same (``hw_margin_probe.py`` at 6 m/s): rear
  calves 84-89 mrad past the stop on 11 % of steps, rear calf |dq| peak 1.22
  of no-load (> 1.0 on 5-6 % of steps), rear wheels peak 1.12 (> 1.0 on
  1.5-2 %), rear wheels on the torque-speed bound 51 % of steps, thighs at
  100 % effort on 12-13 %. So the training rewards can see all of it.
- but it is cheap: on the 6 m/s flat sprint ``calf_limit_overrun`` (-10,
  linear past hard stop - 0.05 rad) costs 0.26 /s against ~9 /s of speed pay
  (directional_progress 4.8, sprint_speed 2.0, stance_retraction 1.4,
  track_lin_vel_x 0.8); nothing charges speed past no-load.

Changes, on every terrain and speed (they are motor and end-stop limits):

1. ``calf_limit_overrun`` weight -10 -> ``CALF_STOP_WEIGHT``: ~2 /s at 35900's
   push-off, about a fifth of the speed pay, so extending the rear calf into
   the stop no longer pays for itself.
2. ``calf_over_no_load`` / ``wheel_over_no_load``
   (:func:`joint_speed_over_no_load`): ``(relu(|dq| / v_nl - 1) / 0.1)^2``,
   only speeds the motor cannot make itself (back-driven). LegClearRobustCalf's
   85 % soft limit cost 0.35-0.6 m/s of top speed; this one leaves everything
   below no-load free.

Not changed, on purpose: the thigh torque (a WARN; ``leg_torque_soft_limit``
already charges use above 90 %) and the wheel's time on its torque-speed bound
(above the 3.87 m/s wheel ceiling a stance wheel is on its curve by physics;
removing it means not running faster than the wheels). Their share of the run
is tracked by the evaluation, not shaped here.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg

# rates measured on 35900, this task, flat, 6 m/s, 0 / 15 kg (policy-rate samples):
CALF_STOP_WEIGHT = -80.0  # 0.26 /s at -10 -> 2.01 / 0.75 /s
NO_LOAD_SCALE = 0.1  # 10 % past no-load costs 1 per joint-step
CALF_NO_LOAD_WEIGHT = -15.0  # 0.061 / 0.125 /s at -1 -> ~0.9 / 1.9 /s
WHEEL_NO_LOAD_WEIGHT = -15.0  # ~0 / 0.002 /s at -1: a guard, rarely paid


def dhav1w_sprint_trot_stride_leg_clear_hw_safe_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """LegClear + the calf end stop and back-driven joint speeds priced to bind."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_h12_env_cfg(play=play)
    R = cfg.rewards
    R["calf_limit_overrun"].weight = CALF_STOP_WEIGHT
    R["calf_over_no_load"] = RewardTermCfg(
        func=xr.joint_speed_over_no_load, weight=CALF_NO_LOAD_WEIGHT,
        params={"scale": NO_LOAD_SCALE, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))},
    )
    R["wheel_over_no_load"] = RewardTermCfg(
        func=xr.joint_speed_over_no_load, weight=WHEEL_NO_LOAD_WEIGHT,
        params={"scale": NO_LOAD_SCALE, "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_wheel_joint",))},
    )
    return cfg
