"""Opt-in stepping stage (``-V2-Step`` tasks), on top of V2-Hard.

V2-Hard plateaued at ~8 cm obstacles (the wheel radius is 8.6 cm): the policy
rolls over what it can and stalls at the rest; ``lift_limb_on_face`` stayed 0.
This stage makes stepping necessary and better paid. Observations, actions and
the network are unchanged, so a V2-Hard checkpoint warm-starts here.

S1  Terrain: flat 0.30, curb_rings 0.40, blocks 0.30; obstacles 6 -> 14 cm
    (most levels are above the wheel radius). Flat stays first (speed exam).
S2  ``lift_limb_on_face`` weight 0.3 -> 1.0, with a RELATIVE stall gate
    (projected speed < 0.5 x |cmd|, clipped to [0.10, 0.50] m/s) so it also
    fires at higher commanded speeds.
S3  ``body_lift_when_stalled`` (existing go2-parity term), weight 0.5: pays
    upward base velocity (<= 0.5 m/s) while stalled -- climbing the trunk onto
    the obstacle.
S4  Hop-vs-step metrics (``mdp/step_metrics.py``) under ``Episode_Metrics/``:
    stepping = airborne_wheels up, flight / base_high stay ~0; hopping = flight,
    base_high and base_vz_abs up.
"""

from __future__ import annotations

import copy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import step_metrics as sm

MIX = {"flat": 0.30, "curb_rings": 0.40, "blocks": 0.30}
OBSTACLE_HEIGHT = (0.06, 0.14)
LIFT_WEIGHT = 1.0
LIFT_STALL_FRAC = 0.5
BODY_LIFT_WEIGHT = 0.5


def apply_stepping(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``cfg`` must already have ``apply_hard_terrain`` applied."""
    gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
    old = gen.sub_terrains
    assert all(k in old for k in MIX), f"apply_hard_terrain first: {list(old)}"
    subs = {}
    for k, share in MIX.items():
        subs[k] = copy.deepcopy(old[k])
        subs[k].proportion = share
        if k != "flat":
            subs[k].height_range = OBSTACLE_HEIGHT
    assert abs(sum(s.proportion for s in subs.values()) - 1.0) < 1e-9
    gen.sub_terrains = subs
    cfg.scene.terrain.terrain_generator = gen
    if play:
        return cfg

    lift = cfg.rewards["lift_limb_on_face"]
    lift.weight = LIFT_WEIGHT
    lift.params = {**lift.params, "projected_velocity_frac": LIFT_STALL_FRAC}
    cfg.rewards["body_lift_when_stalled"] = RewardTermCfg(
        func=gpr.body_lift_when_stalled,
        weight=BODY_LIFT_WEIGHT,
        params={"command_name": "twist", "max_assist_rate": 0.5},
    )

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
