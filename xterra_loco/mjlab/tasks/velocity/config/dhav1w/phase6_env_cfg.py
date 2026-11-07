"""dhav1w ``phase6`` env: Phase5 + a (terrain x difficulty) speed curriculum.

Phase5 reached a 5.7 m/s cap but about 3.9 m/s actual speed, lost ~1.5 terrain
levels, and fell on blocks at speed. Causes found in the runs: one fleet-wide
cap set by a flat-only exam (blocks were commanded 5.7 m/s too), an exam that
let the cap run ~1.8 m/s ahead of the robot, 1 s of settling for 0 -> 5 m/s
jumps, every stage restarting the curriculum at 0.5 m/s, and penalties that
still charged a leg-push gait at top speed.

Phase6 keeps Phase5's observations, actions, actuators and networks (Phase5
checkpoints load unchanged) and changes:

A. Curriculum (``mdp/phase6_curriculums.py``, ``mdp/phase6_commands.py``)
   1. One forward cap per (terrain column, difficulty bin) cell, each with its
      own exam; caps never rise with difficulty inside a column.
   2. Exam thresholds that scale with the cap (relative AND absolute error,
      falls < 6 % above 3.4 m/s), two-strike demotion, ceiling 9 m/s.
   3. Dash lane: 15 % of episodes start with full stick held 12 s from standing.
   4. Settling grows with the speed jump (0.6 s per m/s); fast segments are
      held until 3 s of scored time remain.
   5. Grid carried from teacher to student to fine-tune (``phase6_runner``).
B. Rewards (``mdp/phase6_rewards.py``)
   1. ``joint_pos_penalty``, ``soft_landing``, ``lin_vel_z``, ``smoothness``,
      ``action_rate``, ``ground_reaction_force_moving``: x0.4 above 3.6 m/s
      commanded (unchanged below 3.0).
   2. ``beyond_roll_speed`` paid per m/s (linear), weight 1.5; tracking std
      ceiling 1.6 -> 1.0 m/s (x), 1.08 -> 0.8 (avg xy).
   3. ``adaptive_gait`` (+0.75): best of bound / trot coordination above 3.4 m/s.
   4. Stability at speed: ``flat_orientation`` x2 and ``ang_vel_xy`` x3 at 6 m/s.

Registered as ``...-Phase6-Teacher``, ``-Phase6-Student`` and
``-Phase6-Student-Finetune`` in ``phase6_tasks.py``.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import phase6_rewards as p6r
from xterra_loco.mjlab.tasks.velocity.mdp.phase6_commands import upgrade_to_phase6_command
from xterra_loco.mjlab.tasks.velocity.mdp.phase6_curriculums import speed_grid_from_tracking

from .phase5_env_cfg import dhav1w_phase5_env_cfg

DEFAULT_X_MAX = 9.0
STAIRS_CAP = 1.0           # m/s; Phase3's stairs command cap, kept
ROLL_LIMIT = 3.4           # m/s
RELAXED_PENALTIES = ("joint_pos_penalty", "soft_landing", "lin_vel_z", "smoothness",
                     "action_rate", "ground_reaction_force_moving")
SPEED_SCALED = {"flat_orientation": 1.0, "ang_vel_xy": 2.0}   # gain at 6 m/s
SEED_FRAC = {"flat": 1.0, "random_rough": 0.9, "hf_pyramid_slope": 0.8,
             "hf_pyramid_slope_inv": 0.8, "obstacles": 0.75, "stairs": 1.0}


def phase6_x_max() -> float:
    """Forward ceiling of the speed grid, from ``XT6_X_MAX`` (default 9.0 m/s)."""
    return max(4.0, float(os.environ.get("XT6_X_MAX", DEFAULT_X_MAX)))


def dhav1w_phase6_env_cfg(
    play: bool = False,
    stage: int | None = None,
    role: str = "teacher",
    history: int | None = None,
) -> ManagerBasedRlEnvCfg:
    x_max = phase6_x_max()
    cfg = dhav1w_phase5_env_cfg(play=play, stage=stage, role=role, history=history)
    R = cfg.rewards

    # ---- B1: leg-push gait no longer charged at top speed ----
    for name in RELAXED_PENALTIES:
        t = R.get(name)
        if t is None:
            continue
        R[name] = RewardTermCfg(func=p6r.speed_relaxed, weight=t.weight, params={
            "inner": t.func, "inner_params": dict(t.params), "command_name": "twist",
            "v_on": 3.0, "v_full": 3.6, "relax": 0.6})

    # ---- B4: stability guards grow with speed ----
    for name, gain in SPEED_SCALED.items():
        t = R.get(name)
        if t is None:
            continue
        R[name] = RewardTermCfg(func=p6r.speed_scaled, weight=t.weight, params={
            "inner": t.func, "inner_params": dict(t.params), "command_name": "twist",
            "v_on": 3.0, "v_full": 6.0, "gain": gain})

    # ---- B2: every m/s above the rolling limit pays; slow costs more ----
    R.pop("beyond_roll_speed", None)
    R["beyond_roll_speed_linear"] = RewardTermCfg(
        func=p6r.beyond_roll_speed_linear, weight=1.5,
        params={"command_name": "twist", "v_roll": 3.2, "ramp": 0.4})
    for name, std_max in (("track_lin_vel_x", 1.0), ("track_avg_lin_vel_xy", 0.8)):
        if name in R:
            R[name].params = {**R[name].params, "std_max": std_max}
    prog = R.get("directional_progress")
    if prog is not None:
        prog.params = {**prog.params, "max_progress_rate": x_max}

    # ---- adaptive gait: legs coordinate (bound or trot) when going fast ----
    R["adaptive_gait"] = RewardTermCfg(
        func=p6r.adaptive_gait, weight=0.75,
        params={"sensor_name": "wheels_ground_contact", "command_name": "twist",
                "v_on": ROLL_LIMIT, "v_full": ROLL_LIMIT + 1.0})

    # ---- A: command with per-env caps, dash lane, speed-jump settling ----
    upgrade_to_phase6_command(
        cfg,
        rel_dash_envs=0.0 if play else 0.15,
        dash_hold_s=12.0,
        settle_per_mps=0.0 if play else 0.6,
        hold_after_settle_s=3.0,
    )

    if play:
        twist = cfg.commands["twist"]
        if not os.environ.get("XT_PLAY_CMD"):
            twist.ranges.lin_vel_x = (twist.ranges.lin_vel_x[0], x_max)
        return cfg

    speed = cfg.curriculum["speed_levels"]
    speed.func = speed_grid_from_tracking
    speed.params = {
        "command_name": "twist",
        "x_min": 0.5,
        "x_reverse": 1.0,
        "x_max_by_terrain": {"*": x_max, "stairs": STAIRS_CAP},
        "seed_frac_by_terrain": SEED_FRAC,
        "seed_discount": 0.75,
        "bin_decay": 0.08,
        "num_bins": 4,
        "step": 0.1,
        "min_count": 20000,
        "min_episodes": 60,
        "cooldown_steps": 720,
        "demote_strikes": 2,
        "exam_kwargs": {"roll_limit": ROLL_LIMIT},
    }
    return cfg
