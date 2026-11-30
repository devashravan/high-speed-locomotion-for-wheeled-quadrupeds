"""dhav1w ``phase16`` env: speed above 6 m/s with the deployability gate kept; continued from
``p15_1000``. See ``docs/phase16.md``.

Same deploy contract as Phase8-15 (blind 60 x 24 actor vector, 16 actions, one TorchScript
file with its own gait clock and the mirror). Built on the Phase15 env.

A. Speed (p15_1000: 5.28 m/s on the flat dash; wheels give 3.3 m/s, the rest is the legs):
   1. Leg drive from 3.3 m/s again (stroke / protraction / air time; Phase15 moved it to 3.8).
   2. Front wheels: the instantaneous "max 5 cm behind the hip" rule relaxed to 12 cm from
      5.5 m/s (the end of a push), and a new STRIDE-AVERAGED rule (EMA) that keeps the average
      within 5 cm: wheels under the front of the body on average. The CaT uses the same relaxed rule.
   3. Reach: a front wheel that lands ahead of its hip pays (push through the hip line).
   4. Sprint first: iterations 0-1500 spawn mostly on flat / mild terrain, blended into the full
      mix by 2000 (hard tiles and payloads pulled the top speed down in every phase).
   5. Exploration kept alive: leg std floor 0.20 and entropy 0.0005 (phase16_rl_cfg.py).
B. Deployability / robustness:
   6. Level body at low speed: pitch / roll deadband 1 deg below 1.5 m/s (2 deg from 2.5 m/s).
   7. Stacked runs: the payload is drawn far more often on rough tiles (bars, blocks, rubble,
      curbs, obstacles, steps: 50 %), where p15_1000 fell (10 kg corner on 10 cm bars falls alone).
C. Team decision (2026-11-24): nothing above 10 cm and no payload above 20 kg in training:
   curbs 4-10 cm (was 12), blocks 5-10 cm (was 12), payload 6-20 kg (was 25).
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase16 as p16

from .env_cfgs import AXLE_SITES
from .phase10_env_cfg import SENSOR
from .phase15_env_cfg import HIPS, SEED_15, SHARE_15, X_MAX_15, dhav1w_phase15_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


SHARE_16 = dict(SHARE_15)
SPRINT_16 = {"flat": 0.70, "random_rough": 0.10, "washboard": 0.05, "waves": 0.05, "ridges": 0.03,
             "rubble": 0.02, "obstacles": 0.02, "steps": 0.01, "curbs": 0.01, "blocks": 0.01}
SEED_16 = dict(SEED_15)
X_MAX_16 = dict(X_MAX_15)
MAX_OBSTACLE_16 = 0.10                   # m, team decision: nothing above 10 cm
BLOCK_HEIGHT_16 = (0.05, MAX_OBSTACLE_16)
CURB_HEIGHT_16 = (0.04, MAX_OBSTACLE_16)
PAYLOAD_KG_16 = ((6.0, 12.0), (12.0, 20.0))   # team decision: no payload above 20 kg
ROUGH_16 = ("ridges", "obstacles", "blocks", "rubble", "curbs", "steps")
LEG_DRIVE_V0_16 = 3.3                    # rolling alone gives 3.3 m/s at the 45 rad/s clip
# every height field that sets a tile's tallest feature (Phase13 heights, Phase14 curbs, Phase15 blocks)
HEIGHT_FIELDS = ("noise_range", "obstacle_height_range", "ridge_height_range", "amplitude_range", "height_range")


def cap_heights(gen, h_max: float = MAX_OBSTACLE_16) -> dict:
    """Clip every tile's height range to ``h_max``; returns {name: (field, new range)} for the test."""
    out = {}
    for name, sub in gen.sub_terrains.items():
        for field in HEIGHT_FIELDS:
            rng = getattr(sub, field, None)
            if isinstance(rng, (tuple, list)) and len(rng) == 2 and all(isinstance(v, (int, float)) for v in rng):
                lo, hi = float(rng[0]), float(rng[1])
                new = (min(lo, h_max), min(hi, h_max))
                setattr(sub, field, new)
                out[name] = (field, new)
    return out


def dhav1w_phase16_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase15_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    cmd = "twist_target" if "twist_target" in cfg.commands else "twist"
    v0f, v1f = _f("XT16_FAST_V0", 4.5), _f("XT16_FAST_V1", 5.5)
    fb, fb_fast = _f("XT16_FRONT_BACK", 0.05), _f("XT16_FRONT_BACK_FAST", 0.12)

    # ================= C. nothing above 10 cm, payload <= 20 kg =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        if "blocks" in gen.sub_terrains:
            gen.sub_terrains["blocks"].height_range = BLOCK_HEIGHT_16
        if "curbs" in gen.sub_terrains:
            gen.sub_terrains["curbs"].height_range = CURB_HEIGHT_16
        cap_heights(gen, _f("XT16_MAX_HEIGHT", MAX_OBSTACLE_16))

    # ================= A. speed =================
    # ---- 1. leg drive from 3.3 m/s ----
    v0 = _f("XT16_LEG_V0", LEG_DRIVE_V0_16)
    for k in ("stance_stroke", "swing_protraction", "wheel_air_time"):
        if k in R and "v0" in (R[k].params or {}):
            R[k].params = {**R[k].params, "v0": v0, "v1": v0 + 0.5}
    if "stance_stroke" in R:
        R["stance_stroke"].weight = _f("XT16_STROKE_W", 2.5)

    # ---- 2. front wheels: relaxed instant rule + stride-averaged rule ----
    R["behind_hip"] = RewardTermCfg(
        func=p16.behind_hip16, weight=_f("XT16_BEHIND_W", -10.0),
        params={"site_cfg": axles, "sensor_name": SENSOR, "command_name": cmd, "front_back": fb,
                "front_back_fast": fb_fast, "v0": v0f, "v1": v1f, "rear_back": _f("XT15_REAR_BACK", 0.15)})
    R["front_avg"] = RewardTermCfg(
        func=p16.front_avg16, weight=_f("XT16_AVG_W", -10.0),
        params={"site_cfg": axles, "sensor_name": SENSOR, "avg_back": _f("XT16_AVG_BACK", 0.05),
                "tau_s": _f("XT16_AVG_TAU", 0.4)})
    cat = R.get("cat_constraints")
    if cat is not None:
        params = {k: v for k, v in cat.params.items() if k != "stance_ramp_steps"}
        R["cat_constraints"] = RewardTermCfg(
            func=p16.cat16, weight=cat.weight,
            params={**params, "command_name": cmd, "front_back": fb, "front_back_fast": fb_fast,
                    "v0": v0f, "v1": v1f, "stance_ramp_steps": 0})

    # ---- 3. reach forward at touchdown ----
    R["touchdown_reach"] = RewardTermCfg(
        func=p16.touchdown_reach16, weight=_f("XT16_REACH_W", 3.0),
        params={"site_cfg": axles, "sensor_name": SENSOR, "command_name": cmd, "v0": v0, "v1": v0 + 0.5,
                "ahead_max": _f("XT16_REACH_MAX", 0.15)})

    # ================= B. deployability / robustness =================
    # ---- 6. level body at low speed ----
    R["body_level"] = RewardTermCfg(
        func=p16.body_level16, weight=_f("XT15_LEVEL_W", -5.0),
        params={"command_name": cmd, "deadband_slow": _f("XT16_LEVEL_SLOW_DEG", 1.0) * 3.14159265 / 180.0,
                "deadband_fast": _f("XT15_LEVEL_DEG", 2.0) * 3.14159265 / 180.0})

    # ---- 7. payload: up to 20 kg, mostly on rough tiles ----
    old = cfg.events.pop("sweep_payload", None)
    asset = old.params.get("asset_cfg") if old is not None else SceneEntityCfg("robot", body_names=("base",))
    rough_p = _f("XT16_PAYLOAD_ROUGH", 0.5)
    from mjlab.managers.event_manager import EventTermCfg

    cfg.events["sweep_payload"] = EventTermCfg(
        func=p16.sweep_payload16, mode="reset",
        params={"prob": _f("XT16_PAYLOAD", 0.25), "prob_by_terrain": {n: rough_p for n in ROUGH_16},
                "kg_bands": PAYLOAD_KG_16, "heavy_prob": _f("XT15_HEAVY", 0.3), "asset_cfg": asset})

    if play:
        return cfg

    # ---- 4. curricula: sprint mix first ----
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max_by_terrain": dict(X_MAX_16), "seed_by_terrain": dict(SEED_16)}
    ts = cfg.curriculum.get("terrain_sampler")
    if ts is not None:
        ts.func = p16.terrain_sampler16
        ts.params = {**ts.params, "base_shares": dict(SHARE_16), "sprint_shares": dict(SPRINT_16),
                     "sprint_until": _f("XT16_SPRINT_IT", 1500), "blend_until": _f("XT16_BLEND_IT", 2000)}
    return cfg
