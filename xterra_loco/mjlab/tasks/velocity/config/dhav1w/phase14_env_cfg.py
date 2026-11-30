"""dhav1w ``phase14`` env: stance, ride height and leg drive for speed, continued from ``p13_3500``.
See ``docs/phase14.md``.

Same deploy contract as Phase8-13 (blind 60 x 24 actor vector, 16 actions, one TorchScript
file with its own gait clock and the mirror). Built on the Phase13 env; what changes:

1. Stance geometry while moving (measured on p13_3500: track 0.40 -> 0.31 m, front wheels
   tucked to x = +0.08 m): axles kept >= 0.18 m off the centre line, the most-forward
   grounded axle >= 0.12 m ahead of the base, front-rear gap >= 0.35 m per side;
   self-collision -10 (was -5).
2. Ride height drops with commanded speed: 0.44 m to 3 m/s, 0.38 m from 6 m/s (lower CoM,
   longer stroke). Standing height unchanged (the README's calibrated stance).
3. Leg drive: stance stroke +2.0 (was 1.5). Above ~3.9 m/s (wheel radius 0.086 m x 45 rad/s
   clip) every m/s comes from the leg sweeping back.
4. Speed: half of the mid-episode forward segments commanded around the robot's own speed
   (was a quarter); the Phase13 exam is kept (its shortfall bar already holds the limits at
   what the robot reaches).
5. Cost of transport: the speed penalties (COT, energy, brake, torque) at full strength from
   the first iteration (a warm start re-ran Phase13's half-strength stage A); leg torque
   reserve -1.5.
6. Robustness: a full-width curb tile (decks 4-12 cm, the sweep's ``step``) at 8 %; 15 % of
   resets carry the stacked payload (heavy, CoM in a corner and +10-14 cm up) on top of the
   pushes, friction and actuator randomization.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase14 as p14
from xterra_loco.mjlab.terrains.curb_terrain import HfCurbTerrainCfg

from .env_cfgs import AXLE_SITES
from .phase10_env_cfg import SENSOR
from .phase13_env_cfg import SEED_13, SHARE_13, X_MAX_13, dhav1w_phase13_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


SHARE_14 = {"flat": 0.48, "random_rough": 0.12, "obstacles": 0.07, "steps": 0.05, "curbs": 0.08,
            "ridges": 0.06, "rubble": 0.06, "washboard": 0.05, "waves": 0.03}
SEED_14 = {**SEED_13, "curbs": 4.0}
X_MAX_14 = dict(X_MAX_13)
CURB_HEIGHT_14 = (0.04, 0.12)


def _terrain14(gen) -> None:
    subs = {}
    for name, share in SHARE_14.items():
        if name == "curbs":
            sub = HfCurbTerrainCfg(height_range=CURB_HEIGHT_14, size=gen.sub_terrains["flat"].size)
        else:
            sub = gen.sub_terrains[name]
        sub.proportion = share
        subs[name] = sub
    gen.sub_terrains = subs
    if hasattr(gen, "num_cols"):
        gen.num_cols = len(subs)


def dhav1w_phase14_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase13_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)

    # ---- 6. terrain: + full-width curbs ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and set(SHARE_13) <= set(gen.sub_terrains):
        _terrain14(gen)

    # ---- 1. stance geometry ----
    R["stance_width"] = RewardTermCfg(
        func=p14.stance_width14, weight=_f("XT14_WIDTH_W", -5.0),
        params={"site_cfg": axles, "y_min": _f("XT14_Y_MIN", 0.18)})
    R["front_support"] = RewardTermCfg(
        func=p14.front_support14, weight=_f("XT14_FRONT_W", -10.0),
        params={"site_cfg": axles, "sensor_name": SENSOR, "x_min": _f("XT14_X_FRONT", 0.12)})
    R["leg_clearance"] = RewardTermCfg(
        func=p14.leg_clearance14, weight=_f("XT14_GAP_W", -10.0),
        params={"site_cfg": axles, "d_min": _f("XT14_GAP_MIN", 0.35)})
    if "self_collision" in R:
        R["self_collision"].weight = _f("XT14_SELF_W", -10.0)

    # ---- 2. ride height by speed (replaces the constant-height term) ----
    hk = {"drop": _f("XT14_DROP", 0.06), "v0": 3.0, "v1": 6.0}
    R.pop("base_height", None)
    R["ride_height"] = RewardTermCfg(func=p14.ride_height14, weight=_f("XT14_HEIGHT_W", -20.0), params=hk)

    # ---- 3. leg drive, 5. COT ----
    if "stance_stroke" in R:
        R["stance_stroke"].weight = _f("XT14_STROKE_W", 2.0)
    if "leg_torque_reserve" in R:
        R["leg_torque_reserve"].weight = _f("XT14_RESERVE_W", -1.5)

    # ---- 6. stacked payload on a share of resets (after base_inertia, which it overrides) ----
    bi = cfg.events.get("base_inertia")
    cfg.events["stacked_payload"] = EventTermCfg(
        func=p14.stacked_payload14, mode="reset",
        params={"prob": _f("XT14_STACKED", 0.15),
                **({"asset_cfg": bi.params["asset_cfg"]} if bi is not None else {})})

    # ---- 4. commands around the robot's own speed ----
    tw = cfg.commands["twist"]
    if hasattr(tw, "rel_near_envs") and not play:
        tw.rel_near_envs = _f("XT14_NEAR", 0.5)

    if play:
        return cfg

    # ---- curricula: new terrain in the exam and the sampler; penalties final from iteration 0 ----
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max_by_terrain": dict(X_MAX_14), "seed_by_terrain": dict(SEED_14)}
    ts = cfg.curriculum.get("terrain_sampler")
    if ts is not None:
        ts.params = {**ts.params, "base_shares": dict(SHARE_14)}
    ps = cfg.curriculum.get("penalty_stages")
    if ps is not None:
        ps.params = {**ps.params, "hold_iters": 0, "ramp_iters": 1}
    return cfg
