"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, yaw gate"
(Exp B3e): B3d with forward pay in hard turns gated on following the turn,
a looser turn ladder and B3c's start rows. Train with
:func:`.split_vpies_terrain_gate_rl_cfg.dhav1w_split_vpies_terrain_gate_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B3c run
2026-11-27_21-14-13_b3c_yaw ``model_100.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_turn.dhav1w_phase2_split_vpies_terrain_turn_env_cfg`.

Why (MuJoCo, B3c model_50-149, B3d model_50-149)
  - Forward speed at the command in every hard turn: 4.0 x 1.5 driven at
    3.9-4.0 m/s, 4.5 x 1.0 at 4.5, at every checkpoint of both runs. B3d's
    turn ladder stalled at 3.0 m/s from iteration 60 (lane yaw error 0.32
    against a 0.30 bar); it turns 0.80-0.87 at 3.0 x 1.5 but not above.
  - In a turn the forward terms still pay matching the commanded speed
    (x0.33-0.44 since B3c), so holding speed and missing the turn keeps that
    pay, and slowing pays nothing until the turn works, far lower.
  - B3d started rows 15 / 8 / 9 / 6 and climbed to 15.7 / 10.5 / 12.0 / 8.0;
    in MuJoCo it fell on blocks (100), mixed and step (149). B3c model_100
    (rows 13 / 6 / 8 / 4 at start): no falls.

Changes against B3d
  1. ``track_lin_vel_x``, ``track_lin_vel_x_lin``, ``track_avg_lin_vel_xy``:
     x exp(-((cmd_wz - w_z) / sigma)^2), sigma = max(0.3 |cmd_wz|, 0.15),
     when |cmd vx * cmd wz| > 2 m/s^2 (:func:`rewards.yaw_gated`, inside the
     rough-zone / turn scale). Straight runs and gentle turns unchanged.
  2. Turn ladder: 15 % of envs (B3d 25 %), start at 3.0 m/s (B3d 2.5), up
     below 40 % lane yaw error (B3d 30 %), down above 60 % (B3d 50 %).
  3. Start rows 13 / 6 / 8 / 4 (B3c's; B3d 15 / 8 / 9 / 6); flat cap start 6.0.

Kept: everything else from B3d (no sprint / launch bonus in hard turns,
heading envs 30 %, turn cap 6 m/s^2, yaw pay at speed, overspeed_avg -4),
terminations, events, the actor observations, the deploy contract.

Stop rule (MuJoCo, at 50 / 100 / 150; keep the best, not the last): no falls
on the B3c terrain courses, flat dash held >= 5.9 m/s, yaw 4.0 x 1.5 and
4.5 x 1.0 >= 0.7 of the command (speed allowed to drop), 2.5 m/s yaw no worse
than B3c 100.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_terrain_turn import dhav1w_phase2_split_vpies_terrain_turn_env_cfg

# ---- 1. yaw-gated forward pay ----
_GATED_TERMS = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy")
_GATE = {"gate_accel_min": 2.0, "gate_sigma_frac": 0.3, "gate_sigma_min": 0.15}

# ---- 2. turn ladder ----
_REL_TURN_LADDER_ENVS = 0.15
_LADDER_V_START = 3.0  # m/s, where B3d's ladder stalled
_LADDER_UP_REL_ERR = 0.4
_LADDER_DOWN_REL_ERR = 0.6

# ---- 3. start rows ----
_START_ROWS = {"uneven": 13, "potholes": 6, "blocks": 8, "hurdles": 4}


def dhav1w_phase2_split_vpies_terrain_gate_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_turn_env_cfg(play=play)

    # ================= 1. yaw-gated forward pay =================
    for name in _GATED_TERMS:
        term = cfg.rewards[name]
        assert term.func is xr.tracking_relaxed_turn, name
        params = dict(term.params)
        inner = params.pop("relax_func")
        term.params = {**params, "relax_func": xr.yaw_gated, "gate_func": inner, **_GATE}

    if play:
        return cfg

    # ================= 2. turn ladder =================
    twist = cfg.commands["twist"]
    twist.rel_turn_ladder_envs = _REL_TURN_LADDER_ENVS
    twist.turn_ladder_v_start = _LADDER_V_START
    ladder = cfg.curriculum["turn_ladder"].params
    ladder["up_rel_err"] = _LADDER_UP_REL_ERR
    ladder["down_rel_err"] = _LADDER_DOWN_REL_ERR

    # ================= 3. start rows =================
    cfg.curriculum["speed_terrain_levels"].params["start_level_by_column"] = dict(_START_ROWS)
    return cfg
