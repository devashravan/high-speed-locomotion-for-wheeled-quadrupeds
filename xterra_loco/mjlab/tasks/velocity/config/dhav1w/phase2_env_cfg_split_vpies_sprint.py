"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "sprint" (Exp A10): A8c
(landing, cap holds) with speed paid near the top, effort penalties relaxed
on sprint commands only, a longer front reach allowed, a 7.0 m/s flat
ceiling and a floor under each certified cap. Train with
:func:`.split_vpies_sprint_rl_cfg.dhav1w_split_vpies_sprint_ppo_runner_cfg`
(A7 actor), warm-started from A8b run 2026-11-25_17-25-33_a8b_settle
``model_500.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_landing_hold.dhav1w_phase2_split_vpies_landing_hold_env_cfg`
(not on A9: A9's wider stroke window moved the stroke backward, front reach
+8 -> +6..7 cm, without lengthening it).

Why (A7 model_200, 6.0 m/s command, A9 training env, 5.76 m/s actual)
  Forward tracking near the top barely pays for speed: the exp kernel is
  ~1.8 m/s wide at a 6 m/s command, so closing the whole 0.24 m/s gap lifts
  it ~0.98 -> 1.00; with the linear term, each 0.1 m/s earns ~0.07/s.
  Effort penalties that grow when the legs push harder cost ~1.23/s
  (swing_negative_work 0.31, joint_torque_rate 0.24, action_rate +
  smoothness 0.17, soft_landing 0.12, front_swing_knee_overlap 0.10,
  ground_reaction_force_moving 0.09, joint_torques 0.09,
  joint_velocity_reserve 0.07). Pushing 0.1 m/s faster pays only if it
  costs < ~6 % more effort, so the policy stays where it is. Safety guards
  read ~0 at speed (< 0.02/s together) and are not what holds it back.

Changes against A8c
  1. ``sprint_speed`` +2.0 (new entry, existing function): min(vx, cmd) -
     5.0 m/s, clamped to [0, 2], on forward commands >= 5.0 m/s. Each 0.1 m/s
     above 5 m/s earns +0.2/s (~3x what tracking pays there). Capped at the
     command, so overshooting earns nothing; ``command_overspeed`` still
     prices it. Below 5 m/s commands nothing changes.
  2. Effort penalties x 0.5 on sprint commands (:func:`sprint_relaxed`,
     1.0 at |cmd_x| <= 4.5 m/s -> 0.5 at >= 5.5 m/s): swing_negative_work,
     joint_torque_rate, joint_torques, soft_landing,
     ground_reaction_force_moving, joint_velocity_reserve (~0.46/s freed at
     6 m/s). Kept whole: action_rate / smoothness and the wheel ones (motor
     and gearbox protection on hardware), front_swing_knee_overlap and
     front_stance_braking (waste, not propulsion), every guard.
  3. ``front_touchdown_ahead`` ``x_max`` 0.10 -> 0.15 m (train-env measure,
     ~11-12 cm in MuJoCo), room for a longer front reach. A9 ran with 0.15
     for 800 iterations: the term stayed at 0 and nothing planted ahead.
  4. Speed cap: flat start 5.8 m/s (A8c 6.0), flat ceiling 6.5 -> 7.0 (other
     columns' ceilings unchanged), demote bar 0.12 kept, floor flat 5.5 /
     uneven 4.8 (``min_cap_by_column``): error or falls cannot walk a
     certified cap down (A9: cap 6.2-6.4 both ways, never near the floor).

Kept: every guard (termination, self collision, leg contact, joint limits,
knee-trunk stop, knee fold cap, rear knee stop, wheel clearance, swing floor,
landing terms, motor operating region), A8's braking terms, the trot and
air-time rewards, the wheel soft limit 40/42 rad/s, the deploy contract.

Stop rule (MuJoCo, 6.0 m/s command, every 100 iterations): diagonal
correlation >= 0.5, no-wheel-down share <= 60 %, wheel peak <= 40 rad/s,
knee-trunk min clearance >= 7 cm, peak wheel ground force <= 3x body weight
(A8b 500: 2.5x), leg joint speed peak <= 1.2x no-load (A8b 500: 1.11), no
falls in the 31-command sweep. Progress: held speed at 6.0 above 5.91 m/s.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .phase2_env_cfg_split_vpies_landing_hold import dhav1w_phase2_split_vpies_landing_hold_env_cfg

# ---- 1. speed paid near the top ----
_SPRINT_WEIGHT = 2.0
_SPRINT_FROM = 5.0  # m/s: commands at or above it are paid, speed above it is paid
_SPRINT_CEILING = 7.0  # m/s

# ---- 2. effort relaxed on sprint commands ----
_RELAXED = (
    "swing_negative_work",
    "joint_torque_rate",
    "joint_torques",
    "soft_landing",
    "ground_reaction_force_moving",
    "joint_velocity_reserve",
)
_RELAX = {"relax_command": "twist", "relax_v_lo": 4.5, "relax_v_hi": 5.5, "relax_scale": 0.5}

# ---- 3. front reach ----
_TD_AHEAD_X_MAX = 0.15  # m, train-env measure (A8: 0.10)

# ---- 4. speed cap ----
_TARGET = 7.0  # m/s, flat ceiling (A8c: 6.5)
_CEILINGS = {"flat": 7.0, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s, A8c's except flat
_START_CAPS = {"flat": 5.8, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}  # m/s
_MIN_CAPS = {"flat": 5.5, "uneven": 4.8}  # m/s


def dhav1w_phase2_split_vpies_sprint_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_landing_hold_env_cfg(play=play)

    # ================= 1. pay speed near the top =================
    cfg.rewards["sprint_speed"] = RewardTermCfg(
        func=xr.sprint_speed,
        weight=_SPRINT_WEIGHT,
        params={
            "command_name": "twist",
            "cmd_min": _SPRINT_FROM,
            "v_floor": _SPRINT_FROM,
            "v_ceiling": _SPRINT_CEILING,
        },
    )

    # ================= 2. relax effort on sprint commands =================
    for name in _RELAXED:
        term = cfg.rewards[name]
        term.params = {**term.params, "relax_func": term.func, **_RELAX}
        term.func = xr.sprint_relaxed

    # ================= 3. longer front reach allowed =================
    ahead = cfg.rewards["front_touchdown_ahead"]
    ahead.params = {**ahead.params, "x_max": _TD_AHEAD_X_MAX}

    if not play:
        # ================= 4. cap: start, ceiling, floor =================
        speed = cfg.curriculum["speed_terrain_levels"].params
        speed["target"] = _TARGET
        speed["column_fracs"] = {n: c / _TARGET for n, c in _CEILINGS.items()}
        speed["start_cap_by_column"] = dict(_START_CAPS)
        speed["min_cap_by_column"] = dict(_MIN_CAPS)

    return cfg
