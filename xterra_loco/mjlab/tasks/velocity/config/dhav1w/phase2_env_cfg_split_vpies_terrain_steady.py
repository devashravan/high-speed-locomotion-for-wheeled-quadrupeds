"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, steady" (Exp
B3g): B3c with light self-contact charged and rough-ground speed paid only
while the trunk is steady. Train with
:func:`.split_vpies_terrain_steady_rl_cfg.dhav1w_split_vpies_terrain_steady_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B3c run
2026-11-27_21-14-13_b3c_yaw ``model_100.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_yaw.dhav1w_phase2_split_vpies_terrain_yaw_env_cfg`.

Why (B3c model_100, full A-H sweep: 82 / 93 in spec, 2 falls)
  - 7 of the 11 in-spec failures are self-collisions of 0.00-0.07 s, wheel
    against wheel: FL-RL (367 contact steps), RL-RR (252), FR-RR (57); plus
    FL thigh - trunk (102) on stacked bars. The evaluator
    (scripts/_contacts.py, SelfContactProbe) fails any robot-robot contact;
    training charged and terminated only above 10 N. A10's longer stride
    narrowed the same-side wheel rim gap 11.8 -> 10.6 cm.
  - The 2 falls are stacked bars (10 kg corner COM, 3 x 250 N pushes, random
    friction, 20 ms latency, noise) at 6.5 / 10.9 m, tilt 71-72 deg; stacked
    uneven / bars also drifted 291 / 158 m off the line. Payload 0-15 kg with
    +-7 cm COM, 50-250 N pushes, yaw moment and friction 0.3-1.5 are already
    trained at full range, so this is speed on rough ground under stress.
  - B3e's turn gate let straight speed slide (flat cap 6.0 -> 5.5 floor,
    flat dash 6.00 -> 5.0).

Changes against B3c
  1. ``self_collision`` (``self_collision_cost``): threshold 10 -> 1 N,
     weight -1 -> -2. The self-collision termination stays at 10 N.
  2. Forward terms (``_RELAXED_TRACKING``), inside the rough zone only:
     x max(0.3, exp(-(tilt beyond 10 deg / 15 deg)^2 - (roll / pitch rate
     beyond 1 rad/s / 2 rad/s)^2)) (:func:`rewards.stability_gated`, inside
     the rough-zone / turn scale). Flat column and flat decks unchanged.
  3. Flat cap floor 5.5 -> 6.0 (start 6.0, ceiling 6.4).

Kept: everything else from B3c, yaw setup included (heading envs 30 %, turn
cap 6 m/s^2, yaw pay at speed, forward pay x clip(2 / |vx wz|, 0.25, 1) in
turns), start rows 13 / 6 / 8 / 4, terminations, events, the actor
observations, the deploy contract.

Stop rule (full A-H sweep at 50 / 100 / 150; keep the best, not the last): 0
falls, >= 90 / 93 in spec, flat dash held >= 5.9 m/s.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from .phase2_env_cfg_split_vpies_terrain_yaw import dhav1w_phase2_split_vpies_terrain_yaw_env_cfg

# ---- 1. self-contact ----
_SELF_CONTACT_THRESHOLD = 1.0  # N (B3c 10)
_SELF_CONTACT_WEIGHT = -2.0  # (B3c -1)

# ---- 2. steady on rough ground ----
_STAB = {"stab_free_columns": ("flat",), "stab_zone_margin": 1.0, "stab_tilt_free_deg": 10.0,
         "stab_tilt_sigma_deg": 15.0, "stab_rate_free": 1.0, "stab_rate_sigma": 2.0, "stab_floor": 0.3}

# ---- 3. flat cap floor ----
_FLAT_FLOOR = 6.0  # m/s (B3c 5.5)


def dhav1w_phase2_split_vpies_terrain_steady_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(play=play)

    # ================= 1. self-contact =================
    sc = cfg.rewards["self_collision"]
    sc.weight = _SELF_CONTACT_WEIGHT
    sc.params = {**sc.params, "force_threshold": _SELF_CONTACT_THRESHOLD}

    # ================= 2. steady on rough ground =================
    for name in _RELAXED_TRACKING:
        term = cfg.rewards[name]
        assert term.func is xr.tracking_relaxed_turn, name
        params = dict(term.params)
        inner = params.pop("relax_func")
        term.params = {**params, "relax_func": xr.stability_gated, "stab_func": inner, **_STAB}

    if play:
        return cfg

    # ================= 3. flat cap floor =================
    levels = cfg.curriculum["speed_terrain_levels"].params
    levels["min_cap_by_column"] = {**levels["min_cap_by_column"], "flat": _FLAT_FLOOR}
    return cfg
