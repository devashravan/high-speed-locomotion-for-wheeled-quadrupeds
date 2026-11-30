"""dhav1w ``phase12`` env: high speed from scratch (no warm start). See ``docs/phase12.md``.

Same deploy contract as Phase8-11: blind 60 x 24 actor vector, 16 actions, one TorchScript file
with its own gait clock and the left/right mirror. Built on the Phase11 env (terrain types,
sensors, randomization, commands with running starts and near-speed segments, per-terrain
speed exam, leg-drive rewards); what changes:

1. Terrain: full difficulty range 0 -> 1 over 10 rows. Rows open one at a time while the
   failure share of finished episodes stays under 8 % (``terrain_sampler12``); terrain types
   are drawn from base shares mixed with learning progress (LP-ACRL).
2. Speed: every terrain starts at 1.0 m/s (flat 1.5) and must EARN each +0.25 m/s through the
   exam: fall-or-collision probability of a 15 s run at the limit < 1.5 % to raise,
   > 4 % (two strikes) or > 10 % (at once) to lower. Ceilings: flat 10.5, rough 10.0,
   other terrains 8.5, stairs 1.5. Full stick up to 10 m/s.
3. Strict on falls and collisions:
   * self-collision ends the episode (from iteration 300) and counts as a failure in the
     exam, like a fall or a trunk contact;
   * CaT soft terminations on tilt, tumbling, self-collision and leg-terrain contact,
     ramped in over the first 1000 iterations;
   * ``termination_penalty`` on every non-timeout termination;
   * self-collision penalty x5.
4. Gait: clock f = clip(1.6 + 0.4 |vx|, 2, 6) Hz (6 Hz at 11 m/s); trot imitation strong
   (3.0) for 2000 iterations, relaxed to 0.75 over the next 2000 (IRRL), faded out
   above 5.5-7 m/s as in Phase11; leg-drive rewards (stance retraction to 5 m/s, swing
   protraction) unchanged otherwise.
5. Motors (HOUND): ``leg_torque_reserve`` penalizes leg torque above 90 % of what the
   motor can give at its current speed.
6. Penalties (BlackPanther2): stage-A values for 3000 iterations, ramped to final over 3000.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as mjlab_mdp
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase11 as p11
from xterra_loco.mjlab.tasks.velocity.mdp import phase12 as p12

from .phase11_env_cfg import PENALTY_STAGES_11, SHARE_11, dhav1w_phase11_env_cfg, exam11_kwargs


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


LEG_JOINTS = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
SEED_12 = {"*": 1.0, "flat": 1.5, "random_rough": 1.2, "stairs": 0.8}
X_MAX_12 = {"*": 8.5, "flat": 10.5, "random_rough": 10.0, "stairs": 1.5}
SHARE_12 = dict(SHARE_11)
ROWS_12 = 10
IMITATION_12 = {"gait_imitation": (3.0, 0.75), "gait_clock_contact": (1.0, 0.5)}
PENALTY_STAGES_12 = {k: dict(v) for k, v in PENALTY_STAGES_11.items()}


def gait_freq12() -> tuple[float, float, float, float]:
    return (1.6, 0.40, 2.0, _f("XT12_F_MAX", 6.0))


def exam12_kwargs() -> dict:
    return {**exam11_kwargs(),
            "fall_up": _f("XT12_FALL_UP", 0.015), "fall_down": _f("XT12_FALL_DOWN", 0.04),
            "fall_hard": _f("XT12_FALL_HARD", 0.10)}


def dhav1w_phase12_env_cfg(play: bool = False, stage: int | None = None,
                           history: int | None = None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase11_env_cfg(play=play, stage=stage, history=history)
    R = cfg.rewards

    # ---- 1. terrain: full difficulty range, rows opened by terrain_sampler12 ----
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None and "random_rough" in gen.sub_terrains:
        gen.difficulty_range = (_f("XT12_DIFF_LO", 0.0), _f("XT12_DIFF_HI", 1.0))
        gen.num_rows = int(_f("XT12_ROWS", ROWS_12))
        for k, v in gen.sub_terrains.items():
            v.proportion = SHARE_12.get(k, v.proportion)
        if not play:
            cfg.scene.terrain.max_init_terrain_level = int(_f("XT12_ROWS_START", 2))

    # ---- 4. command: clock to 6 Hz, full stick to 10 m/s ----
    tw = cfg.commands["twist"]
    tw.gait_freq = gait_freq12()
    if not play:
        tw.stick_max = _f("XT12_STICK_MAX", 10.0)

    # ---- 4. gait / leg drive ----
    sr = R.get("stance_retraction")
    if sr is not None:
        sr.params = {**sr.params, "max_rate": _f("XT12_RETRACT_MAX", 5.0)}
    es = R.get("easy_sprint")
    if es is not None:
        es.params = {**es.params, "v_ceiling": 10.5}
    for name, (w0, _w1) in IMITATION_12.items():
        if name in R:
            R[name].weight = w0

    # ---- 3. strict on falls and collisions ----
    cat = R.get("cat_constraints")
    cat_params = {k: v for k, v in (cat.params if cat is not None else {}).items()
                  if k not in ("cat_max", "ramp_steps")}
    R["cat_constraints"] = RewardTermCfg(
        func=p12.cat12, weight=-1.0,
        params={**cat_params, "cat_max": _f("XT12_CAT_MAX", 0.6), "p_self": _f("XT12_CAT_SELF", 0.5),
                "p_leg12": _f("XT12_CAT_LEG", 0.15)})
    R["termination_penalty"] = RewardTermCfg(func=mjlab_mdp.is_terminated, weight=_f("XT12_TERM_W", -200.0))
    if "self_collision" in R:
        R["self_collision"].weight = _f("XT12_SELF_W", -5.0)

    # ---- 5. motors (HOUND) ----
    R["leg_torque_reserve"] = RewardTermCfg(
        func=p12.leg_torque_reserve, weight=_f("XT12_RESERVE_W", -1.0),
        params={"u0": 0.9, "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINTS)})

    # ---- 6. stage-A penalty values ----
    for name, spec in PENALTY_STAGES_12.items():
        t = R.get(name)
        if t is None:
            continue
        for key, (v0, _v1) in spec.items():
            if key == "weight":
                t.weight = v0
            else:
                t.params = {**t.params, key: v0}

    if play:
        return cfg

    cfg.terminations["self_collision"] = TerminationTermCfg(
        func=p12.self_collision_term,
        params={"sensor_name": "self_contact", "force_min": _f("XT12_SELF_FORCE", 5.0),
                "start_iter": _f("XT12_SELF_TERM_ITER", 300)})

    # ---- 2. curricula ----
    cfg.curriculum.pop("penalty_stages", None)
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, "x_max_by_terrain": dict(X_MAX_12), "seed_by_terrain": dict(SEED_12),
                    "exam_kwargs": exam12_kwargs(), "step_up": _f("XT12_STEP", 0.25),
                    "step_down": _f("XT12_STEP", 0.25), "min_exposure_s": _f("XT12_EXAM_S", 4000.0)}
    cfg.curriculum["terrain_sampler"] = CurriculumTermCfg(
        func=p12.terrain_sampler12,
        params={"base_shares": dict(SHARE_12), "rows_start": int(_f("XT12_ROWS_START", 2)),
                "unlock_fail": _f("XT12_UNLOCK_FAIL", 0.08), "relock_fail": _f("XT12_RELOCK_FAIL", 0.20),
                "lp_mix": _f("XT12_LP_MIX", 0.5), "speed_ceiling": max(X_MAX_12.values())})
    cfg.curriculum["stages"] = CurriculumTermCfg(
        func=p12.stages12,
        params={"imitation": dict(IMITATION_12), "penalties": {k: dict(v) for k, v in PENALTY_STAGES_12.items()},
                "imit_hold": int(_f("XT12_IMIT_ITERS", 2000)), "imit_relax": int(_f("XT12_RELAX_ITERS", 2000)),
                "pen_hold": int(_f("XT12_STAGE_A", 3000)), "pen_ramp": int(_f("XT12_STAGE_RAMP", 3000)),
                "cat_ramp": int(_f("XT12_CAT_RAMP", 1000))})
    # the sampler must place robots before speed_levels reads the tile under them
    order = ["stages", "terrain_sampler", "speed_levels"]
    cfg.curriculum = {k: cfg.curriculum[k] for k in order + [k for k in cfg.curriculum if k not in order]}
    assert p11  # speed_levels stays Phase11's speed_cells11
    return cfg
