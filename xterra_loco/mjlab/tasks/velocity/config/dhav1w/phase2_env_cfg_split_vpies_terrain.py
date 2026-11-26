"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain" (Exp B1): A10
(sprint) taken onto rough ground. Speed and terrain level rise together (one
forward cap per tile), a pothole column is added, a fall costs more the harder
the tile, the stride-averaged overshoot is priced, a slow-command lane is
added, and the front hips are kept from swinging out in the air. Train with
:func:`.split_vpies_terrain_rl_cfg.dhav1w_split_vpies_terrain_ppo_runner_cfg`
(A7 actor), warm-started from A10 run 2026-11-26_10-58-24_a10_sprint
``model_200.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_sprint.dhav1w_phase2_split_vpies_sprint_env_cfg`
(A10; A11 is dropped).

Why (A10 run, TensorBoard, iterations 0-599; A10 model_200 rollouts)
  - The uneven cap starts at its ceiling (5.2) and never moves, and rows
    promote whenever the cap is >= 2.0, so uneven rows climbed 0 -> 11 while
    the error is pooled over all 20 rows: rel_err 0.05 -> 0.08 looks fine
    while abs_err rose 0.23 -> 0.37 m/s as the fleet reached harder rows.
    Blocks and hurdles were held at 2.0 / 2.5 m/s on every row.
  - The scenario sweep (``scripts/eval_scenario_dhav1w.sh``) commands the
    deploy max vx on uneven ground with potholes (group A) and on 4/8 cm
    uneven, bars, blocks and a step (group E). Training has no potholes.
  - A10 model_200 overshoots the command: +0.09 m/s at 0.5-1 m/s, +0.14-0.21
    at 3-5 m/s (training env; MuJoCo agrees), and the low commands are rare
    (no slow lane: |cmd| < 0.5 is ~6 % of samples at a 6.5 cap).
  - Front hips swing out to ~10-11 deg late in the swing (MuJoCo, 6 m/s):
    the front wheel lands ~4.5 cm wider than it lifted and is dragged back in
    under load. Rear legs do not.

Changes against A10
  1. Curriculum ``row_speed_and_terrain_levels``: on uneven, potholes, blocks
     and hurdles the forward cap is per row, linear from row 0 to the top
     row (``_ROW_CAPS``, all ending at 6.5 m/s), and an env moves up only on
     an episode with no fall, >= 90 % (65 % on blocks / hurdles / potholes)
     of the commanded run covered, and >= 1 s commanded near its tile's cap
     at <= 12 % error. Per-row-band error and falls are logged. The fixed
     ``||cmd_xy||`` caps on blocks / hurdles are removed (the row cap is the
     cap).
  2. Flat cap: start 5.0, floor 5.0, ceiling 6.5 (A10: 5.8 / 5.5 / 7.0).
     ``target`` stays 7.0, so the tracking kernels' ``std_max`` and
     ``sprint_speed`` are unchanged.
  3. New column ``potholes`` (:class:`BoxPotholeDeckTerrainCfg`): a deck with
     vertical-edged pits 0.25-1.0 x 0.5-1.0 m, 10 % of a 20 x 20 m field,
     depth 2 -> 10 cm by row. Proportions flat / uneven / potholes / blocks
     / hurdles = 0.25 / 0.25 / 0.20 / 0.15 / 0.15 (A10: 0.30 / 0.30 / - /
     0.20 / 0.20).
  4. ``terrain_fall`` (new, -200): a real fall on a terrain tile costs
     another 4 x row / 19 on top of ``termination``'s 4 (so 8 on the top
     row). Reward only: no terrain information reaches the actor.
  5. ``command_overspeed_avg`` (new, -2): the 0.5 s EMA of vx above the
     command by more than 0.03 m/s, scored 1 s after each new command.
     ``command_overspeed`` (per step, 0.1 allowance) is kept.
  6. Slow lane: ``rel_lowspeed_envs`` 0.15 on 0.15-2.0 m/s (A10: off).
  7. ``front_swing_abduction`` (new, -1): front hip more than 4 deg from
     default while the wheel is in the air, straight forward commands >=
     1-2 m/s only.

Kept: every A10 reward, guard and weight, the actor observations, the deploy
contract.

Stop rule (every 100 iterations): MuJoCo held speed at 6.0 >= 6.0 (A10 200:
6.09); pitch sd <= 0.7 deg, roll sd <= 1.1 deg, same-side wheel gap >= 10 cm
(A10 200: 0.64 / 1.06 / 10.6); flat falls in training <= 0.05. Progress:
scenario groups A and E against the A10 200 baseline; tracking error at
0.5 / 1 / 3 / 5 m/s.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import row_speed_and_terrain_levels
from xterra_loco.mjlab.terrains import BoxPotholeDeckTerrainCfg

from .phase2_env_cfg_split_vpies_sprint import dhav1w_phase2_split_vpies_sprint_env_cfg

# ---- 1. one cap per tile ----
_ROW_CAPS = {  # m/s at row 0 and at the top row
    "uneven": (3.0, 6.5),
    "potholes": (2.5, 6.5),
    "blocks": (1.5, 6.5),
    "hurdles": (2.0, 6.5),
}
_ROW_PROMOTE_ERR = 0.12  # relative error near the tile's cap, per episode
_ROW_MIN_BAND_STEPS = 50  # 1 s of steady steps near the tile's cap
_LOW_PROMOTE_RATIO = 0.65  # columns where every obstacle costs a stall and a step

# ---- 2. flat cap ----
_FLAT_START = 5.0
_FLAT_FLOOR = 5.0
_FLAT_CEILING = 6.5

# ---- 3. potholes column ----
_PROPORTIONS = {"flat": 0.25, "uneven": 0.25, "potholes": 0.20, "blocks": 0.15, "hurdles": 0.15}
_POTHOLE_DEPTH = (0.02, 0.10)  # m, row 0 -> top row
_POTHOLE_FIELD_HALF = 10.0  # m

# ---- 4.-7. rewards ----
_TERRAIN_FALL_WEIGHT = -200.0  # x dt 0.02 = -4 x difficulty per fall
_OVERSPEED_AVG_WEIGHT = -2.0
_OVERSPEED_AVG = {"window_s": 0.5, "settle_s": 1.0, "allowance": 0.03, "v0": 0.1, "v1": 0.3}
_LOWSPEED_FRAC = 0.15
_LOWSPEED_RANGE = (0.15, 2.0)  # m/s
_SWING_ABD_WEIGHT = -1.0
_SWING_ABD_TOL = 0.07  # rad (4 deg)
_FALL_TERMS = ("fell_over", "base_contact", "self_collision")


def dhav1w_phase2_split_vpies_terrain_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_sprint_env_cfg(play=play)

    # ================= 3. potholes column =================
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    subs["potholes"] = BoxPotholeDeckTerrainCfg(
        proportion=_PROPORTIONS["potholes"],
        depth_range=_POTHOLE_DEPTH,
        max_radius=_POTHOLE_FIELD_HALF,
    )
    subs = {name: subs[name] for name in _PROPORTIONS}  # column order
    for name, sub in subs.items():
        subs[name] = dataclasses.replace(sub, proportion=_PROPORTIONS[name])
    cfg.scene.terrain.terrain_generator = dataclasses.replace(gen, sub_terrains=subs, num_cols=len(subs))

    # ================= 4. a fall costs more on harder tiles =================
    cfg.rewards["terrain_fall"] = RewardTermCfg(
        func=xr.terrain_fall, weight=_TERRAIN_FALL_WEIGHT, params={"fall_terms": _FALL_TERMS}
    )

    # ================= 5. stride-averaged overshoot =================
    cfg.rewards["command_overspeed_avg"] = RewardTermCfg(
        func=xr.command_overspeed_avg,
        weight=_OVERSPEED_AVG_WEIGHT,
        params={"command_name": "twist", **_OVERSPEED_AVG},
    )

    # ================= 7. front hips held in the air =================
    sensor = cfg.rewards["stance_sweep"].params["sensor_name"]
    cfg.rewards["front_swing_abduction"] = RewardTermCfg(
        func=xr.front_swing_abduction,
        weight=_SWING_ABD_WEIGHT,
        params={
            "sensor_name": sensor,
            "command_name": "twist",
            "asset_cfg": SceneEntityCfg("robot", joint_names=("FL_hip_joint", "FR_hip_joint"), preserve_order=True),
            "wheel_ids": (0, 1),
            "tol": _SWING_ABD_TOL,
        },
    )

    if play:
        return cfg

    # ================= 6. slow lane; row caps replace the fixed obstacle caps =================
    twist = cfg.commands["twist"]
    twist.rel_lowspeed_envs = _LOWSPEED_FRAC
    twist.lowspeed_range = _LOWSPEED_RANGE
    twist.terrain_speed_caps = {}

    # ================= 1. / 2. per-tile caps, flat cap =================
    old = cfg.curriculum.pop("speed_terrain_levels").params
    params = {k: v for k, v in old.items() if k not in ("row_promote_cap_by_column", "command_name")}
    target = float(params["target"])
    params["column_fracs"] = {"flat": _FLAT_CEILING / target}
    params["start_cap_by_column"] = {"flat": _FLAT_START}
    params["min_cap_by_column"] = {"flat": _FLAT_FLOOR}
    params["promote_ratio_by_column"] = {n: _LOW_PROMOTE_RATIO for n in ("potholes", "blocks", "hurdles")}
    params["fall_terms"] = _FALL_TERMS
    cfg.curriculum["speed_terrain_levels"] = CurriculumTermCfg(
        func=row_speed_and_terrain_levels,
        params={
            "command_name": "twist",
            "row_cap_by_column": dict(_ROW_CAPS),
            "row_promote_err": _ROW_PROMOTE_ERR,
            "row_min_band_steps": _ROW_MIN_BAND_STEPS,
            **params,
        },
    )
    return cfg
