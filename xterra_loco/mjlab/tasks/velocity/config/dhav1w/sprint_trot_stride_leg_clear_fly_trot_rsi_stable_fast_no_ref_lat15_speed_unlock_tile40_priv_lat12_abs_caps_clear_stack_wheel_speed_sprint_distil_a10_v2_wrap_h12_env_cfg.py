"""...SprintDistilA10V2Wrap: the v2 env for the wrapper-teacher stage (DISTIL_PROGRESS.md §8).

The teacher is v2 11800 itself with fixed observation-only corrections (``scripts/distil/make_wrapped_teacher.py``,
the teammates' Approach B): it reads the same 720 actor values as the student, so every sample can take its label
(no hidden flag decides who labels what). On top of the v2 env:

1. **Route every terrain** (``distill_route`` over all columns, spawn column): only stack episodes stay with the
   retention anchor, which ``route()`` keeps out through its ``stack`` value. The wrapper is the identity outside
   its own gates, so its labels are the anchor's there.
2. **No ``teacher_a10`` group**: the A10 teacher is gone, and its 50-frame group cost a 3000-value observation.
3. **Motor efficiency** (the edits can't change the gait, so these are rewards):

   * ``thigh_negative_power`` / ``calf_negative_power`` (:func:`...mdp.rewards.joint_negative_power`): v2 11800's
     thighs absorb 252 W and deliver 25 W in the 6 m/s dash (ratio 10; model_10800 2.6) with |tau| p95 31 N m at
     <= 9 rad/s of the measured curve's 24.3. The calves get a third of the weight (they do the stroke's work).
   * ``cruise_leg_motion`` (:func:`...mdp.rewards.cruise_leg_motion`): leg joint speed during a settled straight
     cruise up to 3 m/s on the flat column. v2 11800 puts 27 % of its power into the legs at 3 m/s; the wheels can
     hold it alone (§7.7).
4. **Same-side wheel clearance**: ``wheel_pair_clearance`` -5 -> -10 with the barrier starting at 7 cm (was 5 cm).
   Every self-collision of v2 11800 in the 93-case sweep is a front-left / rear-left wheel touch (E mixed s0, s2,
   uneven 8 cm s0; 15-55 ms, the wheels 0.7-1.5 cm into each other). The self-collision termination already fires
   at 1 N and the ``self_collision`` penalty counts any contact; the evaluator counts any contact.
5. **Body height held at 0.445 m both ways** (the model stands 0.4405 m at the default pose): ``base_height_band``
   (:func:`...mdp.rewards.base_height_band`) charges the height above the terrain outside 0.445 +- 0.02 m, up or
   down, standing included, faded out where the ground under the base is uneven (ray spread 2 -> 5 cm), weight
   -10; ``base_height_moving``'s peak moves 0.48 -> 0.445 m so the two don't pull apart (v2
   11800 runs 0.454 m at 6 m/s, 0.441 m at 3 m/s, sags to 0.414 m with 10 kg forward).

Networks, actor observations and ``deploy.yaml`` are unchanged, so v2's ``model_11800`` resumes into it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg,
)

THIGHS = ("FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint")
CALVES = ("FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint")
LEGS = tuple(f"{l}_{j}_joint" for l in ("FL", "FR", "RL", "RR") for j in ("hip", "thigh", "calf"))
NEGATIVE_POWER_SCALE = 50.0  # W per joint: v2 11800's thighs absorb ~63 W each at 6 m/s -> 1.26 (-0.63/s at -0.5)
NEGATIVE_POWER_WEIGHTS = {"thigh_negative_power": -0.5, "calf_negative_power": -0.15}
CRUISE = {"v_lo": 0.5, "v_hi": 3.0, "v_off": 3.3, "track_tol": 0.25, "speed_ref": 2.0, "terrains": ("flat",)}
WHEEL_PAIR_CLEARANCE = {"weight": -10.0, "safe_gap": 0.07}  # v2: -5.0, 0.05 m
BASE_HEIGHT = {"target": 0.445, "band": 0.02, "scale": 0.05, "spread_full": 0.02, "spread_zero": 0.05}
BASE_HEIGHT_BAND_WEIGHT = -10.0  # 3 cm out of the band: (0.03 / 0.05)^2 = 0.36 -> -3.6 /s
# First run (2026-11-28_19-44-25_distil_wrap, -20, no gate): -4.8 /s, mostly terrain under the base on blocks /
# steps / bars, against +1.25 /s of forward tracking; fell_over 0.22 -> 0.32 per episode batch.
CRUISE_WEIGHT = -1.0  # v2 11800 at 3 m/s: value 0.49 -> -0.49/s; thigh term at 6 m/s: 1.26 -> -0.63/s


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_wrap_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_lat12_abs_caps_clear_stack_wheel_speed_sprint_distil_a10_v2_h12_env_cfg(play=play)

    # 1. every column is the teacher's (stack episodes excluded by route())
    route = cfg.observations["distill_route"].terms["route"].params
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        route["terrains"] = tuple(gen.sub_terrains.keys())
    route["physical"] = False

    # 2. the A10 teacher's input is no longer read
    cfg.observations.pop("teacher_a10", None)

    # 3. motor efficiency
    for name, joints in (("thigh_negative_power", THIGHS), ("calf_negative_power", CALVES)):
        cfg.rewards[name] = RewardTermCfg(
            func=xr.joint_negative_power,
            weight=NEGATIVE_POWER_WEIGHTS[name],
            params={"power_scale": NEGATIVE_POWER_SCALE, "asset_cfg": SceneEntityCfg("robot", joint_names=joints)},
        )
    cfg.rewards["cruise_leg_motion"] = RewardTermCfg(
        func=xr.cruise_leg_motion,
        weight=CRUISE_WEIGHT,
        params={**CRUISE, "asset_cfg": SceneEntityCfg("robot", joint_names=LEGS)},
    )

    # 4. same-side wheel clearance
    cfg.rewards["wheel_pair_clearance"].weight = WHEEL_PAIR_CLEARANCE["weight"]
    cfg.rewards["wheel_pair_clearance"].params["safe_gap"] = WHEEL_PAIR_CLEARANCE["safe_gap"]

    # 5. body height, both ways
    cfg.rewards["base_height_band"] = RewardTermCfg(
        func=xr.base_height_band,
        weight=BASE_HEIGHT_BAND_WEIGHT,
        params={"height_sensor_name": "base_clearance", **BASE_HEIGHT},
    )
    cfg.rewards["base_height_moving"].params["target"] = BASE_HEIGHT["target"]
    return cfg
