"""Opt-in "Mid" stage (``-V2-Mid`` tasks): keep V2-Step's climbing, win back speed.

V2-Step learned to cross ~10-11 cm curbs/blocks, but speed fell (cap 2.75 ->
2.25, held by flat-dash falls) and the hips lean on obstacles. Mid trains both
skills together. Applied on top of V2-Hard (``apply_hard_terrain``); obs,
actions and network are unchanged, so a V2-Step checkpoint warm-starts here.

M1  Terrain: flat 0.35 (the speed exam column), random_rough 0.15, slopes
    0.075 + 0.075, curb_rings 0.20, blocks 0.15. Obstacles span the FULL
    2 -> 14 cm range, so low levels keep rolling fast and high levels keep
    climbing.
M2  ``lift_limb_on_face`` 0.6 (V2-Step 1.0), relative stall gate 0.5 x |cmd|.
M3  ``body_lift_when_stalled`` kept but weaker and gated harder: weight 0.25
    (V2-Step 0.5), paid only for commands > 0.3 m/s while projected speed is
    < 0.15 m/s. V2-Step's 0.30 m/s bar counted every standing start and slow
    command as "stalled" and paid for jumping (the iteration 40-250 collapse).
M4  ``joint_deviation_hip`` -0.10 -> -0.25: keeps the hip (abduction) joints
    near their default so the hips stop splaying onto obstacle edges.
M5  Speed cap starts at 2.0 m/s (V2: 1.0) so a warm start does not spend
    hundreds of iterations re-earning speed the policy already has.
Hop-vs-step metrics (``mdp/step_metrics.py``) as in V2-Step.
"""

from __future__ import annotations

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import step_metrics as sm

MIX = {
    "flat": 0.35,
    "random_rough": 0.15,
    "hf_pyramid_slope": 0.075,
    "hf_pyramid_slope_inv": 0.075,
    "curb_rings": 0.20,
    "blocks": 0.15,
}
OBSTACLE_HEIGHT = (0.02, 0.14)
LIFT_WEIGHT = 0.6
LIFT_STALL_FRAC = 0.5
BODY_LIFT_WEIGHT = 0.25
BODY_LIFT_PARAMS = {"command_threshold": 0.3, "body_velocity_threshold": 0.15, "max_assist_rate": 0.5}
HIP_DEVIATION_WEIGHT = -0.25
CAP_INIT = 2.0


def apply_mid(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``cfg`` must already have ``apply_hard_terrain`` applied."""
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    old = gen.sub_terrains
    assert all(k in old for k in MIX), f"apply_hard_terrain first: {list(old)}"
    subs = {}
    for k, share in MIX.items():  # flat stays first
        subs[k] = copy.deepcopy(old[k])
        subs[k].proportion = share
        if k in ("curb_rings", "blocks"):
            subs[k].height_range = OBSTACLE_HEIGHT
    assert abs(sum(s.proportion for s in subs.values()) - 1.0) < 1e-9
    gen.sub_terrains = subs
    cfg.scene.terrain.terrain_generator = gen
    if play:  # play keeps its fixed commands and no curriculum (as apply_v2)
        return cfg

    # Speed cap start (also the twist range the command starts from).
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "cap_init": CAP_INIT}
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-min(CAP_INIT, speed.params["reverse_max"]), CAP_INIT)

    lift = cfg.rewards["lift_limb_on_face"]
    lift.weight = LIFT_WEIGHT
    lift.params = {**lift.params, "projected_velocity_frac": LIFT_STALL_FRAC}
    cfg.rewards["body_lift_when_stalled"] = RewardTermCfg(
        func=gpr.body_lift_when_stalled,
        weight=BODY_LIFT_WEIGHT,
        params={"command_name": "twist", **BODY_LIFT_PARAMS},
    )
    cfg.rewards["joint_deviation_hip"].weight = HIP_DEVIATION_WEIGHT

    cfg.metrics = dict(cfg.metrics)
    cfg.metrics.update(
        {
            "base_vz_abs": MetricsTermCfg(func=sm.base_vz_abs),
            "base_clearance_max": MetricsTermCfg(func=sm.base_clearance, reduce="max"),
            "base_high": MetricsTermCfg(func=sm.base_high),
            "airborne_wheels": MetricsTermCfg(func=sm.airborne_wheels),
            "flight": MetricsTermCfg(func=sm.flight),
            "long_air": MetricsTermCfg(func=sm.long_air),
        }
    )
    return cfg
