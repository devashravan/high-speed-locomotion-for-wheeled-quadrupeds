"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, clean" (Exp
B3): B2's recipe (B1c fall limits + roll, straightness and front-hip shaping)
restarted from the flat sprint policy instead of the B1 -> B1b -> B1c -> B2
chain, with the terrain cuts applied only where the ground is rough. Train
with :func:`.split_vpies_terrain_clean_rl_cfg.dhav1w_split_vpies_terrain_clean_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from A10 run
2026-11-26_10-58-24_a10_sprint ``model_200.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_smooth.dhav1w_phase2_split_vpies_terrain_smooth_env_cfg`.

Why (MuJoCo, 50 m flat dash at 6 m/s, held speed)
  - A10 model_200 6.09; B1c model_600 5.81; B2 model_100 / 200 / 300 5.39 /
    5.48 / 5.31, flat pitch peak 4.2 deg (B1c) -> 9.6-11.4 deg (B2). Each warm
    start in the chain kept the previous stage's habits; this one drops them.
  - B2 cut forward pay x0.3 on the whole tile of every non-flat column, so
    the flat decks around the blocks / potholes / hurdles fields (most of
    those 100 m tiles) paid sprinting at 0.3 too.
  - B2 yaw at 4.5 / 1.0 rad/s: 0.34-0.47 held (B1c 0.13); it still does not
    slow into turns.

Changes against B2
  1. Forward pay x0.3 (``_RELAXED_TRACKING``,
     :func:`rewards.tracking_relaxed_zone`) and the terrain-only smoothing
     (``action_rate_terrain``, ``smoothness_terrain``, ``ang_vel_xy_terrain``,
     :func:`rewards.rough_zone_only`) only inside the rough zone: the whole
     uneven tile; on blocks / potholes / hurdles the obstacle square
     (``max_radius`` 12 / 12.5 / 30 m) plus 1 m. Full pay on the decks.
  2. Turns: forward pay halved from |cmd wz| > 0.2 rad/s (B2 0.5), so easing
     off into a moderate turn at speed is cheap too.
  3. Start rows 0 on every ramp column (A10 has never seen terrain); flat
     cap start 6.0 (B2's, A10 held 6.09).

Kept: everything else from B2 (roll_attitude, track_bias_yaw / y,
front_hip_splay, forward pay x0.3 on rough ground, fall limits per row,
survival promotion, per-tile caps, obstacles <= 10 cm, flat ceiling 6.4, std
cap 0.4), terminations, events, the actor observations, the deploy contract.

Stop rule (MuJoCo, every 50 iterations; keep the best, not the last): 50 m
flat dash held >= 5.8 m/s and no falls; yaw at 4.5 / 1.0 held; the 8 terrain
courses with line heading hold on 2 seeds, no falls or trunk contact.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from .phase2_env_cfg_split_vpies_terrain_smooth import (
    _TERRAIN_EXTRA,
    dhav1w_phase2_split_vpies_terrain_smooth_env_cfg,
)

# ---- 1. rough zone ----
_ZONE_MARGIN = 1.0  # m beyond each obstacle field's max_radius

# ---- 2. turns ----
_RELAX_YAW_THRESHOLD = 0.2  # rad/s (B2 0.5)

# ---- 3. start rows ----
_START_ROWS = {"uneven": 0, "potholes": 0, "blocks": 0, "hurdles": 0}


def dhav1w_phase2_split_vpies_terrain_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_smooth_env_cfg(play=play)

    # ================= 1. terrain cuts inside the rough zone only =================
    for name in _RELAXED_TRACKING:
        term = cfg.rewards[name]
        assert term.func is xr.tracking_relaxed, name
        term.func = xr.tracking_relaxed_zone
        term.params = {**term.params, "relax_zone_margin": _ZONE_MARGIN,
                       # ================= 2. turns =================
                       "relax_yaw_threshold": _RELAX_YAW_THRESHOLD}

    for name, _base, _weight in _TERRAIN_EXTRA:
        term = cfg.rewards[name]
        assert term.func is xr.terrain_only, name
        params = dict(term.params)
        zone = {"zone_func": params.pop("terrain_func"), "zone_free_columns": params.pop("terrain_free_columns"),
                "zone_margin": _ZONE_MARGIN}
        term.func = xr.rough_zone_only
        term.params = {**params, **zone}

    if play:
        return cfg

    # ================= 3. start rows =================
    cfg.curriculum["speed_terrain_levels"].params["start_level_by_column"] = dict(_START_ROWS)
    return cfg
