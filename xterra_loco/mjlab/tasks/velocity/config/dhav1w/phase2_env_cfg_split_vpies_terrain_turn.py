"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, turn ladder"
(Exp B3d): B3c with a turn ladder, so the policy learns to give up forward
speed in hard turns by itself. Train with
:func:`.split_vpies_terrain_turn_rl_cfg.dhav1w_split_vpies_terrain_turn_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from B3c run
2026-11-27_21-14-13_b3c_yaw ``model_100.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_yaw.dhav1w_phase2_split_vpies_terrain_yaw_env_cfg`.

Why (MuJoCo, B3c model_50 / 100 / 149, 10 s on flat, mean yaw rate)
  - 2.5 m/s x 1.0 / 1.5 rad/s: 0.76-0.78 / 0.92-0.96; 4.0 x 1.5: 0.37-0.39;
    4.5 x 1.0: 0.21-0.23; 6.0 x 1.0: 0.16-0.18. Forward speed stays at the
    command in every hard turn, the same at all three checkpoints.
  - Wheels at 39.5 rad/s (the ~40 rad/s rolling limit, ~3.4 m/s) on the 6 m/s
    yaw run: above that the outer wheels have no headroom, so a hard turn
    needs the robot to come off speed. With B3c's rewards slowing to ~1.7 m/s
    and turning pays more than holding 4 m/s, but the policy never explores a
    2 m/s drop inside a turn.
  - soumil's branch (``new_env_cfg.py``) has no slow-down rule: its speed cap
    rose from 0.5 to 4.0 m/s with turn commands present all the way.

Changes against B3c
  1. Turn-ladder lane, 25 % of envs (``rel_turn_ladder_envs``): |wz| at
     0.6-1.0 of min(1.5, 6.0 / vx), forward command uniform on 1.5 m/s up to
     the ladder speed (under the env's column cap). Curriculum
     ``turn_ladder`` (:func:`curriculums.turn_ladder_level`): ladder speed
     2.5 -> 6.0 m/s in 0.25 steps, up while the lane's yaw error is under
     30 % of the command, down above 50 %. Only the commanded speed moves;
     the speed driven in the turn is the policy's choice (``ladder_vx``).
  2. ``sprint_speed`` and ``launch_speed_deficit`` paid only while the
     commanded turn is gentle, |vx wz| <= 2 m/s^2 (:func:`rewards.straight_only`):
     no bonus for holding speed in a hard turn.
  3. Start rows from B3c at iteration 100 (row means 15.9 / 8.1 / 9.9 / 6.3):
     uneven 15, potholes 8, blocks 9, hurdles 6; flat cap start 6.0.

Kept: everything else from B3c, terminations, events, the actor
observations, the deploy contract.

Stop rule (MuJoCo, at 50 / 100 / 150; keep the best, not the last): mean yaw
rate >= 0.7 of the command at 4.0 x 1.5 and 4.5 x 1.0 (speed allowed to
drop), flat dash held >= 5.9 m/s, the B3c terrain courses with no falls.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import turn_ladder_level

from .phase2_env_cfg_split_vpies_terrain_yaw import dhav1w_phase2_split_vpies_terrain_yaw_env_cfg

# ---- 1. turn ladder ----
_REL_TURN_LADDER_ENVS = 0.25
_LADDER_V_START = 2.5  # m/s, where B3c already turns (0.76-0.96 of 1.0-1.5 rad/s)
_LADDER_V_MAX = 6.0
_LADDER_VX_MIN = 1.5
_LADDER_WZ_FRAC = (0.6, 1.0)
_LADDER_CURRICULUM = {"v_min": _LADDER_V_START, "v_max": _LADDER_V_MAX, "step": 0.25,
                      "up_rel_err": 0.3, "down_rel_err": 0.5, "min_count": 20000, "cooldown_steps": 480}

# ---- 2. no speed bonus in hard turns ----
_SPEED_BONUS_TERMS = ("sprint_speed", "launch_speed_deficit")
_STRAIGHT_ACCEL_MAX = 2.0  # m/s^2 of commanded turn

# ---- 3. start rows ----
_START_ROWS = {"uneven": 15, "potholes": 8, "blocks": 9, "hurdles": 6}


def dhav1w_phase2_split_vpies_terrain_turn_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(play=play)

    # ================= 2. no speed bonus in hard turns =================
    for name in _SPEED_BONUS_TERMS:
        term = cfg.rewards[name]
        assert term.func is xr.tracking_relaxed_turn, name
        params = dict(term.params)
        inner = params.pop("relax_func")
        term.params = {**params, "relax_func": xr.straight_only, "straight_func": inner,
                       "straight_accel_max": _STRAIGHT_ACCEL_MAX}

    if play:
        return cfg

    # ================= 1. turn ladder =================
    twist = cfg.commands["twist"]
    twist.rel_turn_ladder_envs = _REL_TURN_LADDER_ENVS
    twist.turn_ladder_v_start = _LADDER_V_START
    twist.turn_ladder_vx_min = _LADDER_VX_MIN
    twist.turn_ladder_wz_frac = _LADDER_WZ_FRAC
    cfg.curriculum["turn_ladder"] = CurriculumTermCfg(
        func=turn_ladder_level, params={"command_name": "twist", **_LADDER_CURRICULUM}
    )

    # ================= 3. start rows =================
    cfg.curriculum["speed_terrain_levels"].params["start_level_by_column"] = dict(_START_ROWS)
    return cfg
