"""dhav1w ``phase13`` env: speed on the competition's terrain, continued from ``p8_4400_mirror``.
See ``docs/phase13.md``.

Same deploy contract as Phase8-12 (blind 60 x 24 actor vector, 16 actions, one TorchScript
file with its own gait clock and the mirror). Built on the Phase11 env; what changes:

1. Terrain = what is scored (the scenario sweep: uneven 4-8 cm, 10 cm bars / blocks / step; team
   decision 15 Nov: no slopes, no stairs, nothing above ~13 cm). 8 types, mostly flat:
   flat 0.55, rough (uneven, 0.5-8 cm) 0.12, obstacles (blocks 2-10 cm) 0.07, steps (curbs
   3-10 cm) 0.07, ridges (bars 2-10 cm) 0.06, rubble (2-10 cm) 0.06, washboard 0.04, waves
   0.03. Difficulty 0 -> 1 over 10 rows, all open; spawn type and row redrawn every reset
   (``terrain_sampler12``, learning-progress mix 0.25).
2. Wheels as the evaluator: condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001;
   rolling coefficient randomized 0.005-0.015 m per robot (also in play).
3. Speed exam loosened to the team's bars: raise below a 10 % failure chance per 15 s run at
   the limit, lower above 20 % (two strikes) or 35 % (at once). Safety is enforced when
   checkpoints are chosen (the scenario sweep), not by holding the limits down.
4. Leg drive: signed stance stroke (+1.5, back-sweep paid to 5 m/s, forward drag charged);
   sprint pay x2.0 on flat / rough / washboard / waves; swing protraction 0.75.
5. Thresholds: leg torque above 90 % of the motor's torque-speed bound (-1), leg joint
   speed above 85 % of no-load (-1), joint limits x3, flight phase (-0.5),
   self-collision (-5 and a termination that counts as a failure), termination -200.
6. CaT (tilt / tumbling only) capped at 0.05: larger CaT made the team's policies stall.
"""

from __future__ import annotations

import copy
import dataclasses
import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mjlab_mdp
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase12 as p12
from xterra_loco.mjlab.tasks.velocity.mdp import phase13 as p13

from .env_cfgs import AXLE_SITES
from .phase7_env_cfg import TARGET
from .phase10_env_cfg import SENSOR
from .phase11_env_cfg import dhav1w_phase11_env_cfg, exam11_kwargs


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
WHEEL_GEOM = "^[FR][LR]_wheel_collision$"

SHARE_13 = {"flat": 0.55, "random_rough": 0.12, "obstacles": 0.07, "steps": 0.07, "ridges": 0.06,
            "rubble": 0.06, "washboard": 0.04, "waves": 0.03}
# heights at difficulty 0 -> 1 (m); every type tops out at the sweep's 8-10 cm
HEIGHTS_13 = {"random_rough": ("noise_range", (0.005, 0.08)),
              "obstacles": ("obstacle_height_range", (0.02, 0.10)),
              "steps": ("obstacle_height_range", (0.03, 0.10)),
              "ridges": ("ridge_height_range", (0.02, 0.10)),
              "rubble": ("noise_range", (0.02, 0.10)),
              "washboard": ("amplitude_range", (0.01, 0.05)),
              "waves": ("amplitude_range", (0.02, 0.08))}
ROWS_13 = 10
# Start limits for the evaluator's wheels (rolling drag costs ~1 m/s against p8_4400's limits).
SEED_13 = {"*": 3.0, "flat": 4.25, "random_rough": 3.75, "ridges": 3.25, "steps": 3.0, "obstacles": 2.75,
           "rubble": 2.75}
X_MAX_13 = {"*": 8.0, "flat": 9.5, "random_rough": 9.0}


def exam13_kwargs() -> dict:
    return {**exam11_kwargs(),
            "fall_up": _f("XT13_FALL_UP", 0.10), "fall_down": _f("XT13_FALL_DOWN", 0.20),
            "fall_hard": _f("XT13_FALL_HARD", 0.35)}


def eval_wheel_collision(robot) -> None:
    """Wheel geoms as in the official robot file (``xmls/dhav1w.xml``): condim 6 (sliding,
    torsional and rolling friction), friction 0.8 / 0.02 / 0.01, solimp width 0.001."""
    out, found = [], False
    for c in robot.collisions:
        c = copy.deepcopy(c)
        if WHEEL_GEOM in (c.condim or {}):
            found = True
            for field, value in (("condim", 6), ("friction", (0.8, 0.02, 0.01)), ("solimp", (0.9, 0.95, 0.001))):
                setattr(c, field, {**(getattr(c, field) or {}), WHEEL_GEOM: value})
        out.append(c)
    assert found, "no wheel collision entry to replace"
    robot.collisions = tuple(out)


def _terrain13(gen) -> None:
    subs = {}
    for name in SHARE_13:
        sub = copy.deepcopy(gen.sub_terrains[name])
        if name in HEIGHTS_13:
            field, rng = HEIGHTS_13[name]
            assert hasattr(sub, field), f"{name}: {type(sub).__name__} has no {field}"
            setattr(sub, field, rng)
            if hasattr(sub, "scale_with_difficulty"):
                sub.scale_with_difficulty = True
        sub.proportion = SHARE_13[name]
        subs[name] = sub
    gen.sub_terrains = subs
    if hasattr(gen, "num_cols"):
        gen.num_cols = len(subs)
    gen.difficulty_range = (0.0, 1.0)
    gen.num_rows = int(_f("XT13_ROWS", ROWS_13))


def _prune_terrain_keys(cfg, old: set[str], keep: set[str]) -> None:
    """Drop removed terrain types from every terrain-keyed dict (command caps, reward / curriculum params)."""
    def prune(d):
        if isinstance(d, dict) and d and all(isinstance(k, str) for k in d) and set(d) - {"*"} <= old \
                and set(d) - {"*"} - keep:
            return {k: v for k, v in d.items() if k == "*" or k in keep}
        return d

    for c in cfg.commands.values():
        for f in dataclasses.fields(c):
            v = getattr(c, f.name)
            nv = prune(v)
            if nv is not v:
                setattr(c, f.name, nv)
    for group in (cfg.rewards, cfg.curriculum, cfg.events):
        for t in group.values():
            if t is not None and t.params:
                t.params = {k: prune(v) for k, v in t.params.items()}


def dhav1w_phase13_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase11_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards

    # ---- 1. terrain: the competition's ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "random_rough" in gen.sub_terrains:
        old = set(gen.sub_terrains)
        _terrain13(gen)
        _prune_terrain_keys(cfg, old, set(gen.sub_terrains))
        if not play:
            cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1

    # ---- 2. wheels as the evaluator, rolling resistance randomized ----
    eval_wheel_collision(cfg.scene.entities["robot"])
    cfg.events["wheel_rolling"] = EventTermCfg(
        func=dr.geom_friction, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", geom_names=(WHEEL_GEOM,)), "operation": "abs",
                "axes": [2], "shared_random": True,
                "ranges": (_f("XT13_ROLL_LO", 0.005), _f("XT13_ROLL_HI", 0.015))})

    # ---- 4. leg drive ----
    gate = {"command_name": TARGET, "v0": 3.0, "v1": 3.5}
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    R.pop("stance_retraction", None)
    R["stance_stroke"] = RewardTermCfg(
        func=p13.stance_stroke13, weight=_f("XT13_STROKE_W", 1.5),
        params={"sensor_name": SENSOR, "site_cfg": axles, "max_back": 5.0, "max_fwd": 1.0, **gate})
    es = R.get("easy_sprint")
    if es is not None:
        es.weight = _f("XT13_SPRINT_W", 2.0)
        es.params = {**es.params, "terrains": ("flat", "random_rough", "washboard", "waves")}
    if "swing_protraction" in R:
        R["swing_protraction"].weight = _f("XT13_PROTRACT_W", 0.75)

    # ---- 5. thresholds ----
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINTS)
    R["leg_torque_reserve"] = RewardTermCfg(
        func=p12.leg_torque_reserve, weight=_f("XT13_RESERVE_W", -1.0), params={"u0": 0.9, "asset_cfg": legs})
    R["leg_speed_reserve"] = RewardTermCfg(
        func=p13.leg_speed_reserve13, weight=_f("XT13_SPEED_RESERVE_W", -1.0),
        params={"u0": 0.85, "max_excess": 0.5, "asset_cfg": legs})
    if "joint_pos_limits" in R:
        R["joint_pos_limits"].weight *= _f("XT13_LIMITS_X", 3.0)
    R["no_wheel_down"] = RewardTermCfg(
        func=p13.no_wheel_down13, weight=_f("XT13_FLIGHT_W", -0.5),
        params={"sensor_name": SENSOR, "command_name": "twist"})
    if "self_collision" in R:
        R["self_collision"].weight = _f("XT13_SELF_W", -5.0)
    R["termination_penalty"] = RewardTermCfg(func=mjlab_mdp.is_terminated, weight=_f("XT13_TERM_W", -200.0))

    # ---- 6. CaT: tilt / tumbling only, small ----
    cat = R.get("cat_constraints")
    if cat is not None:
        cat.params = {**cat.params, "cat_max": _f("XT13_CAT_MAX", 0.05)}

    if play:
        return cfg

    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=p12.self_collision_term,
        params={"sensor_name": "self_contact", "force_min": _f("XT13_SELF_FORCE", 5.0), "start_iter": 0.0})

    # ---- 1, 3. curricula: spawn sampler, loosened speed exam ----
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max_by_terrain": dict(X_MAX_13), "seed_by_terrain": dict(SEED_13),
                    "exam_kwargs": exam13_kwargs(), "min_exposure_s": _f("XT13_EXAM_S", 3000.0)}
    cfg.curriculum["terrain_sampler"] = CurriculumTermCfg(
        func=p12.terrain_sampler12,
        params={"base_shares": dict(SHARE_13), "rows_start": int(gen.num_rows) - 1 if gen is not None else 0,
                "lp_mix": _f("XT13_LP_MIX", 0.25), "speed_ceiling": max(X_MAX_13.values())})
    # the sampler must place robots before speed_levels reads the tile under them
    order = ["terrain_sampler", "speed_levels"]
    cfg.curriculum = {k: cfg.curriculum[k] for k in order + [k for k in cfg.curriculum if k not in order]}
    return cfg
