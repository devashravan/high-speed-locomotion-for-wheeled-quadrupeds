"""dhav1w ``phase10`` env: Phase8 continued from ``model_4400`` with member A's
leg-propulsion rewards, a strict fall exam and a flat-ground speed push.

Same deploy contract as Phase8 (blind 60 x 24 actor vector, 16 actions). The
mirror-symmetric actor is in ``phase10_rl_cfg.py``. See ``docs/phase10.md``.

1. Gait: Phase8's trot clock and reference stay, at their RELAXED weights from
   the first iteration (the donor is past the relaxation). Added, gated on the
   target speed of the tile under the robot (3.0 -> 3.5 m/s): ``stance_retraction``,
   ``wheel_brake``, ``wheel_air_time``; ``wheel_overspeed``. Action-rate and
   smoothness penalties fade 0.8 (was 0.6) at speed.
2. Exam: raise a cell only below 1 % falls, lower it above 2.5 % (was 5 % / 12 %),
   at once above 8 %; 120 episodes per exam (was 40); tighter shortfall bars;
   a fall is charged to the tile it happened on.
3. Flat: spawn share 0.14 -> 0.22, dash lane 0.15 -> 0.25, ``flat_sprint`` reward,
   flat ceiling ``XT10_FLAT_MAX`` (7.0 m/s).
4. ``actual_speed`` curriculum term: measured speed per terrain, in TensorBoard
   next to the caps.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase10 as p10

from .env_cfgs import AXLE_SITES
from .phase7_env_cfg import TARGET
from .phase8_env_cfg import EXAM_8, SHARE_8, dhav1w_phase8_env_cfg

WHEELS = tuple(f"{leg}_wheel_joint" for leg in ("FL", "FR", "RL", "RR"))
SENSOR = "wheels_ground_contact"
FLAT_SHARE_10 = 0.22
SHARE_10 = {k: (FLAT_SHARE_10 if k == "flat" else v * (1.0 - FLAT_SHARE_10) / (1.0 - SHARE_8["flat"]))
            for k, v in SHARE_8.items()}


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def exam10() -> dict:
    up, down = _f("XT10_FALL_UP", 0.01), _f("XT10_FALL_DOWN", 0.025)
    return {**EXAM_8,
            "hi_fall_up": up, "hi_fall_down": down, "lo_fall_up": up, "lo_fall_down": down,
            "hard_fall_frac": _f("XT10_FALL_HARD", 0.08),
            # shortfall against the tile's target: raise below 20 % and 0.55 m/s (+0.10 per m/s
            # above the rolling limit); lower above 35 % or 0.45 m/s past the raise bar
            "hi_promote_err": 0.20, "abs_up_at_roll": 0.55, "abs_up_slope": 0.10,
            "hi_demote_err": 0.35, "abs_down_margin": 0.45}


def dhav1w_phase10_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase8_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards

    p10.upgrade_to_phase10_command(
        cfg, **({} if play else {"rel_dash_envs": _f("XT10_DASH", 0.25)}))

    # ---- 1. leg propulsion (member A's Phase3 Sprint / Robust), on the tile's target speed ----
    gate = {"command_name": TARGET, "v0": 3.0, "v1": 3.5}
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheels = SceneEntityCfg("robot", joint_names=WHEELS, preserve_order=True)
    R["stance_retraction"] = RewardTermCfg(
        func=p10.stance_retraction, weight=_f("XT10_RETRACT_W", 1.0),
        params={"sensor_name": SENSOR, "site_cfg": axles, "max_rate": 2.0, **gate})
    R["wheel_brake"] = RewardTermCfg(
        func=p10.wheel_brake, weight=-_f("XT10_BRAKE_W", 3.0e-3),
        params={"sensor_name": SENSOR, "site_cfg": axles, "wheel_cfg": wheels, **gate})
    R["wheel_air_time"] = RewardTermCfg(
        func=p10.wheel_air_time, weight=_f("XT10_AIR_W", 1.0),
        params={"sensor_name": SENSOR, "max_air": 0.25, "min_air": 0.05, **gate})
    R["wheel_overspeed"] = RewardTermCfg(
        func=p10.wheel_overspeed, weight=-0.005, params={"wheel_cfg": wheels, "limit": 44.0})
    for name in ("action_rate", "smoothness"):
        t = R.get(name)
        if t is not None and "relax" in (t.params or {}):
            t.params = {**t.params, "relax": 0.8}

    # ---- 3. flat-ground speed ----
    R["flat_sprint"] = RewardTermCfg(
        func=p10.flat_sprint, weight=_f("XT10_FLAT_W", 1.5),
        params={"command_name": "twist", "v_floor": 3.0, "cmd_min": 3.5, "v_ceiling": _f("XT10_FLAT_MAX", 7.0)})

    # the donor is past Phase8's ramps: CaT at full strength, imitation relaxed
    cat = R.get("cat_constraints")
    if cat is not None:
        cat.params = {**cat.params, "ramp_steps": 1}
    for name, w in (("gait_imitation", _f("XT8_RELAX_W", 0.75)), ("gait_clock_contact", 0.5),
                    ("energy_eff", 1.5), ("cot_excess", -0.4)):
        if name in R:
            R[name].weight = w

    if play:
        return cfg

    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        for k, v in gen.sub_terrains.items():
            v.proportion = SHARE_10.get(k, v.proportion)

    relax = cfg.curriculum.get("imitation_relaxation")
    if relax is not None:
        relax.params = {**relax.params, "hold_iters": -1, "relax_iters": 1}

    # ---- 2. exam ----
    speed = cfg.curriculum["speed_levels"]
    xmax = dict(speed.params.get("x_max_by_terrain") or {})
    xmax["flat"] = _f("XT10_FLAT_MAX", 7.0)
    speed.func = p10.speed_grid10          # -> Phase8's speed_grid_seeded -> Phase6 exam (params["inner"])
    speed.params = {**speed.params, "x_max_by_terrain": xmax, "exam_kwargs": exam10(),
                    "min_episodes": int(_f("XT10_EXAM_EPISODES", 120)), "step": _f("XT10_CAP_STEP", 0.15)}

    # ---- 4. measured speed next to the caps ----
    cfg.curriculum["actual_speed"] = CurriculumTermCfg(
        func=p10.actual_speed_log, params={"command_name": "twist"})
    return cfg

