"""dhav1w ``phase15`` env: deployable posture + blocks + the sweep's payload; continued from ``p14_1500``.
See ``docs/phase15.md``.

Same deploy contract as Phase8-14 (blind 60 x 24 actor vector, 16 actions, one TorchScript
file with its own gait clock and the mirror). Built on the Phase14 env.

A. XTerra review meeting (deployability gate before speed / COT), measured on p14_1500:
   1. Level body near stance height: |pitch| / |roll| beyond 2 deg penalized (p14_1500 rode 4-5 deg
      nose-down at 0-1.5 m/s); ride height held at the stance height at every speed (Phase14 dropped
      it 6 cm at speed: "base too low" / "large height changes" were flagged).
   2. Hips at 0: squared hip ab/adduction at every speed, plus a CaT above 0.30 rad (p14_1500:
      0.24 rad in at speed). Hip at 0 is what keeps the track at 0.40 m.
   3. Wheels under the front of the body: a grounded front axle may sit at most 5 cm behind its hip,
      a rear axle 15 cm (p14_1500: front 0.16 m behind the hips at speed), plus a CaT on the front.
   4. Safe gap between legs at every speed: FL-FR / RL-RR axle distance >= 0.32 m (surface gap
      ~0.27 m; standing 0.34 m), plus a CaT below 0.28 m (p14_1500: 8 cm at the closest).
   5. Smooth joints: action-rate / smoothness relaxed by 40 % at speed (was 80 %).
   6. Legs only when the wheels run out: stroke / protraction / air-time rewards start at 3.8 m/s
      (wheel limit 0.086 m x 45 rad/s = 3.87 m/s; was 3.0), so 3-4 m/s is rolled, not stepped.
B. p14_1500's 9 sweep failures:
   7. Blocks (``blocks_10cm_s0``, ``mixed_s0``): a box-built ``blocks`` tile like the sweep's (30-60 cm
      boxes, up to 5-12 cm, vertical faces, scattered so one wheel hits) at 8 %; a wheel-impact
      penalty above ~3x body weight.
   8. Payload (``m25_corner``, ``stack_*``): the sweep's payload rebuilt exactly - a 6-25 kg box
      placed so the WHOLE-ROBOT CoM moves +-5-7 cm in x / y and +10-14 cm up - on 25 % of resets
      (replaces Phase14's trunk-only stacked event, which reached about half that shift).
   9. Knee fold (``stack_*``): calves penalized past -2.55 rad (limit -2.8; the stacked failures
      sat at -2.83..-2.90 with the calf on the hip).
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase15 as p15
from xterra_loco.mjlab.terrains.block_terrain import BoxBlocksTerrainCfg

from .env_cfgs import AXLE_SITES
from .phase10_env_cfg import SENSOR
from .phase14_env_cfg import SEED_14, SHARE_14, X_MAX_14, dhav1w_phase14_env_cfg


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


SHARE_15 = {"flat": 0.45, "random_rough": 0.12, "obstacles": 0.05, "steps": 0.04, "curbs": 0.07,
            "blocks": 0.08, "ridges": 0.06, "rubble": 0.06, "washboard": 0.04, "waves": 0.03}
SEED_15 = {**SEED_14, "blocks": 3.0}
X_MAX_15 = dict(X_MAX_14)
BLOCK_HEIGHT_15 = (0.05, 0.12)
HIPS = SceneEntityCfg("robot", joint_names=(".*_hip_joint",))
LEG_DRIVE_V0 = 3.8                      # wheel limit 0.086 m x 45 rad/s = 3.87 m/s


def _terrain15(gen) -> None:
    subs = {}
    for name, share in SHARE_15.items():
        if name == "blocks":
            sub = BoxBlocksTerrainCfg(height_range=BLOCK_HEIGHT_15, density=_f("XT15_BLOCK_DENSITY", 0.12),
                                      size=gen.sub_terrains["flat"].size)
        else:
            sub = gen.sub_terrains[name]
        sub.proportion = share
        subs[name] = sub
    gen.sub_terrains = subs
    if hasattr(gen, "num_cols"):
        gen.num_cols = len(subs)


def dhav1w_phase15_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase14_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)

    # ================= A. review meeting: deployable posture =================
    # ---- A1. level body near stance height ----
    R["body_level"] = RewardTermCfg(func=p15.body_level15, weight=_f("XT15_LEVEL_W", -5.0),
                                    params={"deadband": _f("XT15_LEVEL_DEG", 2.0) * 3.14159265 / 180.0})
    if "ride_height" in R:
        R["ride_height"].params = {**R["ride_height"].params, "drop": _f("XT15_DROP", 0.0)}

    # ---- A2. hips at 0 (replaces the weak L1 hip deviation) ----
    R.pop("joint_deviation_hip", None)
    R["hip_zero"] = RewardTermCfg(func=p15.hip_zero15, weight=_f("XT15_HIP_W", -4.0), params={"asset_cfg": HIPS})

    # ---- A3. wheels under the front of the body ----
    R["behind_hip"] = RewardTermCfg(
        func=p15.behind_hip15, weight=_f("XT15_BEHIND_W", -10.0),
        params={"site_cfg": axles, "sensor_name": SENSOR, "front_back": _f("XT15_FRONT_BACK", 0.05),
                "rear_back": _f("XT15_REAR_BACK", 0.15)})

    # ---- A4. safe gap between legs at every speed ----
    R["lateral_gap"] = RewardTermCfg(func=p15.lateral_gap15, weight=_f("XT15_GAP_W", -10.0),
                                     params={"site_cfg": axles, "d_min": _f("XT15_GAP_MIN", 0.32)})
    for k in ("stance_width", "leg_clearance"):      # Phase14's stance terms: now at every speed
        if k in R:
            R[k].params = {**R[k].params, "v0": 0.0, "v1": 0.05}

    # ---- A2-A4 as constraints (on top of Phase7's tilt / tumbling CaT) ----
    cat = R.get("cat_constraints")
    if cat is not None:
        R["cat_constraints"] = RewardTermCfg(
            func=p15.cat15, weight=cat.weight,
            params={**cat.params, "site_cfg": axles, "sensor_name": SENSOR, "hip_cfg": HIPS,
                    "hip_free": _f("XT15_HIP_FREE", 0.30), "p_hip": _f("XT15_CAT_HIP", 0.03),
                    "front_back": _f("XT15_FRONT_BACK", 0.05), "p_front": _f("XT15_CAT_FRONT", 0.03),
                    "gap_cat": _f("XT15_GAP_CAT", 0.28), "p_gap": _f("XT15_CAT_GAP", 0.03),
                    "stance_ramp_steps": int(24 * _f("XT15_CAT_RAMP_IT", 300)),
                    "cat_max15": _f("XT15_CAT_MAX", 0.06)})

    # ---- A5. smooth joints at speed ----
    relax = _f("XT15_RELAX", 0.4)
    for k in ("action_rate", "smoothness"):
        if k in R and "relax" in (R[k].params or {}):
            R[k].params = {**R[k].params, "relax": relax}

    # ---- A6. legs only past the wheel limit ----
    for k in ("stance_stroke", "swing_protraction", "wheel_air_time"):
        if k in R and "v0" in (R[k].params or {}):
            R[k].params = {**R[k].params, "v0": LEG_DRIVE_V0, "v1": LEG_DRIVE_V0 + 0.5}

    # ================= B. p14_1500's sweep failures =================
    # ---- B7. terrain: + box blocks; wheel impacts ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and set(SHARE_14) <= set(gen.sub_terrains):
        _terrain15(gen)
    R["wheel_impact"] = RewardTermCfg(
        func=p15.wheel_impact15, weight=_f("XT15_IMPACT_W", -1.0),
        params={"sensor_name": SENSOR, "f0": _f("XT15_IMPACT_F0", 700.0)})

    # ---- B8. the sweep's payload (replaces Phase14's trunk-only stacked event) ----
    old = cfg.events.pop("stacked_payload", None)
    bi = cfg.events.get("base_inertia")
    asset = (old.params.get("asset_cfg") if old is not None else None) or (
        bi.params["asset_cfg"] if bi is not None else SceneEntityCfg("robot", body_names=("base",)))
    cfg.events["sweep_payload"] = EventTermCfg(
        func=p15.sweep_payload15, mode="reset",
        params={"prob": _f("XT15_PAYLOAD", 0.25), "heavy_prob": _f("XT15_HEAVY", 0.3), "asset_cfg": asset})

    # ---- B9. knee fold ----
    R["knee_fold"] = RewardTermCfg(
        func=p15.knee_fold15, weight=_f("XT15_KNEE_W", -10.0),
        params={"q_min": _f("XT15_KNEE_MIN", -2.55),
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_calf_joint",))})

    if play:
        return cfg

    # ---- curricula: blocks in the exam and the sampler; the stage schedule keeps A5 ----
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max_by_terrain": dict(X_MAX_15), "seed_by_terrain": dict(SEED_15)}
    ts = cfg.curriculum.get("terrain_sampler")
    if ts is not None:
        ts.params = {**ts.params, "base_shares": dict(SHARE_15)}
    ps = cfg.curriculum.get("penalty_stages")
    if ps is not None:
        sched = {k: dict(v) for k, v in ps.params["schedule"].items()}
        for k in ("action_rate", "smoothness"):
            if k in sched and "relax" in sched[k]:
                sched[k]["relax"] = (relax, relax)
        ps.params = {**ps.params, "schedule": sched}
    return cfg
