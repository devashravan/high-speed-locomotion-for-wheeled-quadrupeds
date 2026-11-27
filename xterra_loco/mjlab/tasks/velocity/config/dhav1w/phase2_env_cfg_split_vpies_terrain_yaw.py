"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, yaw" (Exp B3c):
B3 with turns at speed paid properly. Train with
:func:`.split_vpies_terrain_yaw_rl_cfg.dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B3 run
2026-11-27_17-48-19_b3_clean_v2 ``model_500.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_clean.dhav1w_phase2_split_vpies_terrain_clean_env_cfg`.

Why (MuJoCo, B3 model_100-599, 10 s on flat, mean yaw rate over the steady part)
  - 2.5 m/s x 1.0 rad/s: 0.74-0.76; 4.5 x 0.5: 0.11-0.13; 4.5 x 1.0:
    0.19-0.24; 6.0 x 0.3: 0.06-0.08. Forward speed stays at the command, so
    the policy gives the turn up to hold speed, at every checkpoint.
  - B3 never trained heading envs (``rel_heading_envs`` 0); the evaluator
    drives every track with a heading / line controller. The 500 sweep's
    10 kg corner payload and stacked-uneven runs drifted 106 / 172 m off the
    line and stopped.

Changes against B3
  1. Commands: ``max_turn_accel`` 4.5 -> 6.0 m/s^2 (full 1.5 rad/s up to
     4.0 m/s, 1.0 at 6.0); heading envs 30 % (random world heading on
     (-pi, pi), stiffness 0.5, the yaw command clipped to the same turn cap).
  2. Forward pay in turns (``_RELAXED_TRACKING``,
     :func:`rewards.tracking_relaxed_turn`): x clip(2.0 / |vx wz|, 0.25, 1)
     instead of x0.5 above 0.2 rad/s. Full pay up to 2 m/s^2 of commanded
     turn; 0.8 at 2.5 x 1.0, 0.44 at 4.5 x 1.0, 0.33 at the 6 m/s^2 cap (4.0 x
     1.5, 6.0 x 1.0); the 0.25 floor binds only past 8 m/s^2. The rough-zone
     cut x0.3 is kept (min of the two).
  3. ``track_ang_vel_z_fast`` (:func:`rewards.track_ang_vel_z_at_speed`),
     weight 2.0: linear yaw kernel (scale 1.0 rad/s), ramped in over
     |cmd vx| 2.0 -> 4.0 m/s, on commands with |wz| >= 0.1.
  4. ``command_overspeed_avg`` -2 -> -4 (B3: +5-7 % held at a 3.0 m/s
     command, unchanged over 600 iterations).
  5. Start rows from B3 at iteration 500 (row means 13.8 / 6.9 / 8.7 / 4.9):
     uneven 13, potholes 6, blocks 8, hurdles 4; flat cap start 6.0.

Kept: everything else from B3, terminations, events, the actor
observations, the deploy contract.

Stop rule (MuJoCo, at 50 / 100 / 150; keep the best, not the last): mean yaw
rate >= 0.7 of the command at 2.5 / 4.5 / 6.0 m/s, flat dash held >= 5.8 m/s,
3.0 m/s command held <= 3.09, the B3 terrain courses with no falls.
"""

import dataclasses
import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_terrain_clean import dhav1w_phase2_split_vpies_terrain_clean_env_cfg
from .phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING

# ---- 1. commands ----
_MAX_TURN_ACCEL = 6.0  # m/s^2 (B3 4.5)
_REL_HEADING_ENVS = 0.3
_HEADING_RANGE = (-math.pi, math.pi)

# ---- 2. forward pay in turns ----
_TURN_ACCEL_FREE = 2.0  # m/s^2 of commanded turn at full forward pay
_TURN_FLOOR = 0.25

# ---- 3. yaw pay at speed ----
_YAW_FAST_WEIGHT = 2.0
_YAW_FAST_PARAMS = {"command_name": "twist", "scale": 1.0, "vx_min": 2.0, "vx_full": 4.0, "wz_min": 0.1}

# ---- 4. overshoot ----
_OVERSPEED_AVG_WEIGHT = -4.0  # B3 -2

# ---- 5. start rows ----
_START_ROWS = {"uneven": 13, "potholes": 6, "blocks": 8, "hurdles": 4}


def dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_clean_env_cfg(play=play)

    # ================= 1. commands =================
    twist = cfg.commands["twist"]
    twist.max_turn_accel = _MAX_TURN_ACCEL
    twist.heading_command = True
    twist.rel_heading_envs = _REL_HEADING_ENVS
    twist.ranges = dataclasses.replace(twist.ranges, heading=_HEADING_RANGE)

    # ================= 2. forward pay in turns =================
    for name in _RELAXED_TRACKING:
        term = cfg.rewards[name]
        assert term.func is xr.tracking_relaxed_zone, name
        params = dict(term.params)
        params.pop("relax_yaw_threshold")
        params.pop("relax_yaw_scale")
        term.func = xr.tracking_relaxed_turn
        term.params = {**params, "relax_turn_accel_free": _TURN_ACCEL_FREE, "relax_turn_floor": _TURN_FLOOR}

    # ================= 3. yaw pay at speed =================
    cfg.rewards["track_ang_vel_z_fast"] = RewardTermCfg(
        func=xr.track_ang_vel_z_at_speed, weight=_YAW_FAST_WEIGHT, params=dict(_YAW_FAST_PARAMS)
    )

    # ================= 4. overshoot =================
    cfg.rewards["command_overspeed_avg"].weight = _OVERSPEED_AVG_WEIGHT

    if play:
        return cfg

    # ================= 5. start rows =================
    cfg.curriculum["speed_terrain_levels"].params["start_level_by_column"] = dict(_START_ROWS)
    return cfg
