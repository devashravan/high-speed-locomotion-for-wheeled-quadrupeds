"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, smooth" (Exp
B2): B1c (terrain, safe rows) with roll, straightness and front-hip posture
shaping, extra leg smoothing on terrain tiles only, and forward pay on
terrain cut further. Train with
:func:`.split_vpies_terrain_smooth_rl_cfg.dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B1c run
2026-11-27_10-46-05_b1c_safe ``model_600.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_safe.dhav1w_phase2_split_vpies_terrain_safe_env_cfg`.

Why (B1c model_600, MuJoCo, 6 m/s)
  - 80 m uneven without heading hold: heading -15.6 deg, lateral -17 m, so it
    leaves the uneven strip after ~4 s (video) and the rest is flat ground.
    With heading hold it stays on (lateral 0.1 m): held 5.21 m/s, roll peak
    11.5 deg, pitch peak 11.5 deg, yaw-rate spikes 1.6 rad/s.
  - Front hips splay outward ("swimming"): 3.3 deg mean on flat (p95 8.8);
    on uneven 6-8 deg mean, p95 12-16 deg in swing. Rear hips sit 4 deg in.
  - Yaw at speed: holds 0.13-0.17 of 1.0 rad/s at 4.5 m/s, ~0 of 0.3 at 6.
  - Branch Arpit_MoE (Clear model_6800, smooth on uneven at 5.5 m/s) carries
    roll_attitude -30 g_y^2, track_bias_yaw/y -3, leg action_rate -0.08,
    smoothness -0.04, ang_vel_xy -0.2; none of the first two exist here.

Changes against B1c (penalty sizes measured on B1c model_600 in MuJoCo,
6 m/s flat / 80 m uneven with heading hold, weight x mean value per second)
  1. ``roll_attitude`` (new, :func:`rewards.roll_sin2`, -30): 0.008 /s flat,
     0.077 /s uneven.
  2. ``track_bias_yaw`` / ``track_bias_y`` (new, :func:`rewards.track_bias_avg`,
     -3 each, 1 s mean beyond 0.01 rad/s / 0.02 m/s): 0.007 / 0.000 /s flat,
     0.12 / 0.14 /s uneven. On a turn the robot cannot follow at speed the
     yaw one charges the shortfall (~2.5 /s at 4.5 m/s x 1.0 rad/s); forward
     pay is already halved in turns, so slowing into the turn is the cheap
     answer.
  3. ``front_hip_splay`` (new, :func:`rewards.front_hip_splay`, -2): front
     hip outward beyond 2 deg, stance and swing, straight forward commands:
     ~0.09 /s flat. ``front_swing_abduction`` kept.
  4. Terrain tiles only (:func:`rewards.terrain_only`): extra
     ``action_rate`` -0.01, ``smoothness`` -0.005 (legs) and ``ang_vel_xy``
     -0.1, i.e. 2x B1c's there; 0 on flat. Everywhere they would cost ~0.2 /s
     of flat sprint (action_rate legs 17.5 /step at 6 m/s).
  5. Forward pay on terrain x 0.5 -> x 0.3 (``relax_terrain_scale``; turns
     stay x 0.5). B1c still tracked its terrain cap to ~15 % error on the top
     uneven rows; row promotion (>= 60 % of the commanded run, down below
     30 %) keeps it moving.
  6. Start rows where B1c stood at ~600: uneven 14, potholes 8, blocks 9,
     hurdles 5 (B1c 14.9 / 8.5 / 9.7 / 5.9); flat cap start 6.0 (B1c held
     6.1-6.2).

Expected flat cost of 1-3 at 6 m/s: ~0.1 /s against ~0.7 /s of forward
reward; 4-5 are 0 on flat.

Kept: everything else from B1c (fall limits per row, survival promotion,
per-tile caps, obstacles <= 10 cm, flat floor 5.5 / ceiling 6.4, std cap
0.4), terminations, events, the actor observations, the deploy contract.

Stop rule (MuJoCo, every 100 iterations): 50 m flat dash peak >= 5.9 and
held >= 5.6 m/s (B1c 600: 5.93 / 5.81); no falls or trunk contact. Progress:
80 m uneven without heading hold stays on the strip (lateral well under B1c's
15-25 m), roll peak under B1c's 11.5-17.8 deg, front hip outward p95 under
8 deg on flat, yaw held at 4.5 / 1.0 above 0.15.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from .phase2_env_cfg_split_vpies_terrain_safe import dhav1w_phase2_split_vpies_terrain_safe_env_cfg

# ---- 1. roll ----
_ROLL_WEIGHT = -30.0

# ---- 2. straightness ----
_BIAS = (("track_bias_yaw", "yaw", -3.0, 0.01), ("track_bias_y", "y", -3.0, 0.02))  # name, axis, weight, dead zone
_BIAS_TAU_S = 1.0
_BIAS_WARMUP_S = 1.0

# ---- 3. front hip splay ----
_SPLAY_WEIGHT = -2.0
_SPLAY_TOL = 0.035  # rad (2 deg)

# ---- 4. terrain-only smoothing (added on top of the existing terms) ----
_TERRAIN_EXTRA = (("action_rate_terrain", "action_rate", -0.01),
                  ("smoothness_terrain", "smoothness", -0.005),
                  ("ang_vel_xy_terrain", "ang_vel_xy", -0.1))

# ---- 5. forward pay on terrain ----
_RELAX_TERRAIN_SCALE = 0.3  # B1b / B1c: 0.5

# ---- 6. start rows, flat cap start ----
_START_ROWS = {"uneven": 14, "potholes": 8, "blocks": 9, "hurdles": 5}  # B1c at ~600
_FLAT_START = 6.0


def dhav1w_phase2_split_vpies_terrain_smooth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_safe_env_cfg(play=play)

    # ================= 1. roll =================
    cfg.rewards["roll_attitude"] = RewardTermCfg(func=xr.roll_sin2, weight=_ROLL_WEIGHT)

    # ================= 2. straightness =================
    for name, axis, weight, dead_zone in _BIAS:
        cfg.rewards[name] = RewardTermCfg(
            func=xr.track_bias_avg,
            weight=weight,
            params={"command_name": "twist", "axis": axis, "tau_s": _BIAS_TAU_S,
                    "dead_zone": dead_zone, "warmup_s": _BIAS_WARMUP_S},
        )

    # ================= 3. front hip splay =================
    cfg.rewards["front_hip_splay"] = RewardTermCfg(
        func=xr.front_hip_splay,
        weight=_SPLAY_WEIGHT,
        params={
            "command_name": "twist",
            "asset_cfg": SceneEntityCfg("robot", joint_names=("FL_hip_joint", "FR_hip_joint"), preserve_order=True),
            "outward_sign": (1.0, -1.0),
            "tol": _SPLAY_TOL,
        },
    )

    # ================= 4. terrain-only smoothing =================
    for name, base, weight in _TERRAIN_EXTRA:
        src = cfg.rewards[base]
        cfg.rewards[name] = RewardTermCfg(
            func=xr.terrain_only,
            weight=weight,
            params={**src.params, "terrain_func": src.func, "terrain_free_columns": ("flat",)},
        )

    # ================= 5. forward pay on terrain =================
    for name in _RELAXED_TRACKING:
        cfg.rewards[name].params["relax_terrain_scale"] = _RELAX_TERRAIN_SCALE

    if play:
        return cfg

    # ================= 6. start rows, flat cap start =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["start_level_by_column"] = dict(_START_ROWS)
    params["start_cap_by_column"] = {"flat": _FLAT_START}
    return cfg
