"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "legwork" (Exp A6): A4 with
the swing's thigh braking priced and a soft guard on the rear knee stop.

Builds on :func:`.phase2_env_cfg_split_vpies_launch.dhav1w_phase2_split_vpies_launch_env_cfg`
(A4: Phase 2 + stroke pay, 5 cm flat swing, launch term), NOT on A5 (cadence):
A5's model_300 ran 4.88 m/s at a 5.7 m/s command against A4 model_300's 5.34
(best 5.20 vs 5.45), its front thigh swing range fell 0.51 -> 0.42 rad and the
leg share of speed 2.46 -> 2.07 m/s once its fast-swing caps (4 cm, 0.16 s)
and the -2.0 rear knee stop applied. Train with
:func:`.split_vpies_legwork_rl_cfg.dhav1w_split_vpies_legwork_ppo_runner_cfg`
(A4's network and PPO), warm-started from A4 run 2026-11-23_13-09-55_a4_launch
``model_300.pt``. Only rewards and the curriculum's start change: the strict
warm start loads.

What A4 model_300 does in the swing (MuJoCo, 5.7 m/s command, 5.38 actual,
measured 2026-11-24 by decomposing each axle's motion over the thigh and knee
joint axes):
  - Knee +50 W (front) / +46 W (rear) per leg; thigh -47 W / -29 W at the
    same time. The knee folds and throws the leg forward, the thigh brakes
    it. At 4.5 m/s: knee +36, thigh -29 W per front leg.
  - Thigh speed at the 95th percentile 43 % (front) / 27 % (rear) of
    no-load; knee 85 % / 99-100 %. The rear knee is the most saturated joint.
  - In stance the thigh already carries 89 % (front) / 70 % (rear) of the
    axle's sweep against the hip, at ~10 / 5 W: the ground carries the leg.

Changes against A4
  1. Curriculum starts at model_300's best: flat 5.5 (its top speed, 5.45 at
     a 5.5 command), uneven 5.0, blocks 2.0, hurdles 2.5 m/s.
  2. ``swing_negative_work`` (:func:`swing_negative_work`, thigh + calf of
     every leg whose wheel is off the ground): braking power in the swing.
     Stance stays free (landing absorption).
  3. ``rear_knee_stop`` (:func:`joint_upper_stop` on the rear calves, margin
     0.03 rad) at -0.5: a soft guard on leaning on the extension stop, not
     A5's -2.0.

Watch: thigh / knee swing power with the leg-work probe (thigh braking down,
knee positive work down or thigh positive work up), top speed per checkpoint
(eval_policy forward 4.5-6.0) against model_300's 5.45, CoT at 4.5 m/s within
5 % of 0.677.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import LEG_ORDER
from .phase2_env_cfg_split_vpies_launch import dhav1w_phase2_split_vpies_launch_env_cfg

# ---- 1. curriculum starting point ----
_START_CAPS = {"flat": 5.5, "uneven": 5.0, "blocks": 2.0, "hurdles": 2.5}  # m/s

# ---- 2. swing braking ----
_SWING_NEG_WEIGHT = -0.002  # per W
_SWING_JOINTS = tuple(j for leg in LEG_ORDER for j in (f"{leg}_thigh_joint", f"{leg}_calf_joint"))

# ---- 3. rear knee off its extension stop ----
_KNEE_STOP_WEIGHT = -0.5
_KNEE_STOP_MARGIN = 0.03  # rad
_REAR_CALVES = ("RL_calf_joint", "RR_calf_joint")


def dhav1w_phase2_split_vpies_legwork_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_launch_env_cfg(play=play)

    # ================= 1. start where model_300 is =================
    if not play:
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["start_cap_by_column"] = dict(_START_CAPS)

    # ================= 2. swing braking =================
    cfg.rewards["swing_negative_work"] = RewardTermCfg(
        func=xr.swing_negative_work,
        weight=_SWING_NEG_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", joint_names=_SWING_JOINTS, preserve_order=True),
        },
    )

    # ================= 3. rear knees off the extension stop =================
    cfg.rewards["rear_knee_stop"] = RewardTermCfg(
        func=xr.joint_upper_stop,
        weight=_KNEE_STOP_WEIGHT,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=_REAR_CALVES, preserve_order=True),
            "margin": _KNEE_STOP_MARGIN,
        },
    )

    return cfg
