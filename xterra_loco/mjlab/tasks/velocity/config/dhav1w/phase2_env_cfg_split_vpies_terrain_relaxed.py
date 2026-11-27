"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, relaxed" (Exp
B1b): B1 (terrain) with forward-speed pay halved on rough tiles and during
clear turns, terrain rows promoted on survival, obstacles held to the problem
statement's ~10 cm and spread over the whole run, a 6.4 m/s flat ceiling and a
lower action-std cap. Train with
:func:`.split_vpies_terrain_relaxed_rl_cfg.dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B1 run
2026-11-26_20-50-30_b1_terrain ``model_300.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain.dhav1w_phase2_split_vpies_terrain_env_cfg`.

Why (B1 run 2026-11-26_20-50-30_b1_terrain, 1000 iterations; MuJoCo evals)
  - Flat speed falls checkpoint by checkpoint: 50 m dash held 5.88 (300),
    5.60 (500), 5.87 (700), 5.72 (800), 5.63 (900), 5.57 (999) m/s;
    A10 model_200: 6.09. 300 is the best of B1 on speed, stability and yaw.
  - From ~iteration 330 the obstacle columns sit where falls stop them: they
    promote at 65 % of the commanded run and most of an episode is flat ground
    outside the obstacle field (blocks 18 m, hurdles 24 m, potholes 20 m
    across vs 30-50 m run per episode). Falls on their hard rows 25-48 %,
    self-collision ends 0.13 -> 0.95, forward tracking 1.50 -> 1.32. Uneven,
    rough over the whole tile and promoted at 90 %, stayed at 1-2 % falls.
  - Top-row blocks 15 cm and hurdles 12 cm, above the wheel radius (8.6 cm)
    and the problem statement's ~10 cm.
  - Wheel std reached its 0.5 cap at ~iteration 415, as in every stage since A5.
  - Yaw at speed is out of the training range: |vx wz| is capped at 3 m/s^2,
    and B1 model_300 holds wz 0.72 of 1.0 at 2.5 m/s, 0.22 at 4.5 m/s.
  - Priority (the user): fastest on flat; on terrain (hidden eval only)
    slower is fine as long as it does not fall.

Changes against B1
  1. ``tracking_relaxed`` wraps the forward-speed terms (track_lin_vel_x,
     track_lin_vel_x_lin, track_avg_lin_vel_xy, sprint_speed,
     launch_speed_deficit): x 0.5 on any non-flat tile and while |cmd wz| >
     0.5 rad/s (min of the two, not product). Flat, straight: unchanged.
     Reward only; the actor sees no terrain information.
  2. ``max_turn_accel`` 3.0 -> 4.5 m/s^2, so turns like 4.5 m/s x 1.0 rad/s
     are trained (the forward pay is halved during them, so slowing into a
     turn is cheap).
  3. Terrain rows promote on survival: no fall and >= 60 % of the commanded
     run (every column; B1: 90 % uneven, 65 % others, plus 1 s near the
     tile's cap at <= 12 % error, now off); down on a fall or < 30 %.
  4. Per-tile caps (row 0 -> top row): uneven 3.0 -> 6.4, potholes 4.5 ->
     6.4, blocks 3.5 -> 6.4, hurdles 3.5 -> 6.4 m/s. Envs start on the rows
     B1 had reached at iteration ~300 (``start_level_by_column``: uneven 5,
     potholes 7, blocks 7, hurdles 6), since B1's checkpoints carry no rows.
  5. Obstacles: blocks 5 -> 10 cm (B1 15) over a 24 m square (B1 18 m, same
     count, so sparser); hurdles 4 -> 10 cm (B1 12) out to 30 m (B1 12);
     potholes field 25 m across (B1 20) at 8 % holes (B1 10).
  6. Flat cap: start 5.8, floor 5.5, ceiling 6.4 (B1: 5.0 / 5.0 / 6.5).

Kept: every B1 reward and weight (terrain_fall, command_overspeed_avg,
front_swing_abduction, the slow lane), terminations, events, actor
observations, the deploy contract.

Stop rule (MuJoCo, every 100 iterations): once the flat cap has reached 6.0,
the 50 m flat dash must keep peak >= 5.9 and held >= 5.6 m/s; 10 cm terrain
run with no trunk contact; no falls in any eval. Progress: flat held above
B1 300's 5.88 toward A10's 6.09; yaw held at 2.5 / 1.0 and 4.5 / 1.0 above
B1 300's 0.72 / 0.22.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_terrain import dhav1w_phase2_split_vpies_terrain_env_cfg

# ---- 1. forward pay relaxed on terrain and in turns ----
_RELAXED_TRACKING = (
    "track_lin_vel_x",
    "track_lin_vel_x_lin",
    "track_avg_lin_vel_xy",
    "sprint_speed",
    "launch_speed_deficit",
)
_RELAX = {
    "relax_command": "twist",
    "relax_terrain_scale": 0.5,
    "relax_free_columns": ("flat",),
    "relax_yaw_threshold": 0.5,  # rad/s
    "relax_yaw_scale": 0.5,
}

# ---- 2. turns at speed ----
_MAX_TURN_ACCEL = 4.5  # m/s^2 (B1: 3.0)

# ---- 3. promotion on survival ----
_PROMOTE_RATIO = 0.6
_DEMOTE_RATIO = 0.3

# ---- 4. per-tile caps, start rows ----
_ROW_CAPS = {"uneven": (3.0, 6.4), "potholes": (4.5, 6.4), "blocks": (3.5, 6.4), "hurdles": (3.5, 6.4)}
_START_ROWS = {"uneven": 5, "potholes": 7, "blocks": 7, "hurdles": 6}  # B1 at iteration ~300

# ---- 5. obstacles ----
_BLOCK_HEIGHT = (0.05, 0.10)  # m, row 0 -> top row
_BLOCK_FIELD_HALF = 12.0  # m (B1 9)
_HURDLE_HEIGHT = (0.04, 0.10)  # m
_HURDLE_FIELD_HALF = 30.0  # m (B1 12)
_POTHOLE_FIELD_HALF = 12.5  # m (B1 10)
_POTHOLE_FRACTION = 0.08  # (B1 0.10)

# ---- 6. flat cap ----
_FLAT_START = 5.8
_FLAT_FLOOR = 5.5
_FLAT_CEILING = 6.4


def dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_env_cfg(play=play)

    # ================= 1. forward pay relaxed on terrain and in turns =================
    for name in _RELAXED_TRACKING:
        term = cfg.rewards[name]
        term.params = {**term.params, "relax_func": term.func, **_RELAX}
        term.func = xr.tracking_relaxed

    # ================= 5. obstacles =================
    gen = cfg.scene.terrain.terrain_generator
    subs = dict(gen.sub_terrains)
    subs["blocks"] = dataclasses.replace(subs["blocks"], height_range=_BLOCK_HEIGHT, max_radius=_BLOCK_FIELD_HALF)
    subs["hurdles"] = dataclasses.replace(subs["hurdles"], height_range=_HURDLE_HEIGHT, max_radius=_HURDLE_FIELD_HALF)
    subs["potholes"] = dataclasses.replace(
        subs["potholes"], max_radius=_POTHOLE_FIELD_HALF, hole_fraction=_POTHOLE_FRACTION
    )
    cfg.scene.terrain.terrain_generator = dataclasses.replace(gen, sub_terrains=subs)

    if play:
        return cfg

    # ================= 2. turns at speed =================
    cfg.commands["twist"].max_turn_accel = _MAX_TURN_ACCEL

    # ================= 3. / 4. / 6. curriculum =================
    params = cfg.curriculum["speed_terrain_levels"].params
    target = float(params["target"])
    params["row_cap_by_column"] = dict(_ROW_CAPS)
    params["start_level_by_column"] = dict(_START_ROWS)
    params["row_min_band_steps"] = 0  # survival, not speed, promotes a row
    params["row_promote_err"] = float("inf")
    params["promote_ratio"] = _PROMOTE_RATIO
    params["promote_ratio_by_column"] = {}
    params["demote_ratio"] = _DEMOTE_RATIO
    params["column_fracs"] = {"flat": _FLAT_CEILING / target}
    params["start_cap_by_column"] = {"flat": _FLAT_START}
    params["min_cap_by_column"] = {"flat": _FLAT_FLOOR}
    return cfg
