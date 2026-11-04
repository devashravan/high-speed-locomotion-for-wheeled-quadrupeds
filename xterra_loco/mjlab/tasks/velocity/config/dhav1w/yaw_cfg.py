"""Opt-in Batch C (``-V2-Yaw`` tasks): straight-line heading-hold + balanced turning.

Applied on top of V2-Mid (``apply_mid``). Terrain, climbing rewards, obs,
actions and network are unchanged, so a V2-Mid checkpoint RESUMES here (speed
cap and per-env terrain levels restored, no warm-start collapse).

Measured on V2-Mid 1200 / 1499 (custom eval traces): the 100 m dash drifted
-233 / -29 deg from a constant yaw-rate bias of -0.066 / -0.017 rad/s (it
fully explains the heading change), and turns at 3 m/s reached only 55 % of a
+1 rad/s (left) command vs 69-83 % to the right; in place both ~73-78 %.

Y1  Heading-hold reward ``track_ang_vel_z_hold`` (new, logged on its own):
    exp(-w^2 / 0.08^2) while commanded straight and moving. The general yaw
    kernel (std 0.5) stays unchanged for turning.
Y2  Command lanes (``mdp/commands.py``, all opt-in), on the envs not already
    standing / at cap: turn at speed 15 %, turn in place 10 %, straight at
    speed 15 %; turn signs 50/50; heading control off in these lanes. The
    held at-cap dash (25 %) stays the main straight lane.
Y3  Loose feasible-yaw clamp |w| <= 0.5 g / |vx| (friction is randomized down
    to 0.04, so mu 0.5 is a conservative command heuristic, not a guarantee).
    Inactive while the yaw cap is <= 1.6 rad/s at 3 m/s.
Y4  80 % of yaw commands ramp at 2 rad/s^2 (joystick-like), 20 % step.
Y5  Yaw curriculum ``yaw_levels`` (``xterra_loco/curriculum/yaw.py``): yaw cap
    1.0 -> 2.0 in 0.25 steps, raised only when left-at-speed, right-at-speed
    AND in-place each pass (rel. error <= 0.25) and heading-hold mean |w|
    <= 0.05 rad/s. Logs left/right/place errors and the signed hold bias.
Y6  Speed: the cap is SET to 3.0 m/s when this task first runs (also on a
    resume from a checkpoint at 3.25) and may then rise by 0.25 per decision
    only if the flat exam passes with >= 240 episodes (was 120: one lucky
    125-episode exam raised V2-Mid to 3.25) AND the dashes hold heading (mean
    |yaw rate| < 0.05 rad/s).
Y7  Lateral command range +-1.0 -> +-0.3 m/s (the policy reached ~0.05 m/s of
    0.5; side-stepping is a separate experiment). ``deploy.yaml`` records the
    ranges this task actually trains on.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.curriculum import yaw_from_tracking
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

CAP = 3.0
SPEED_PARAMS = {"cap_init": CAP, "cap_override": CAP, "min_episodes": 240, "max_hold_yaw_up": 0.05}
LANES = {
    "rel_turn_speed_envs": 0.15,
    "rel_turn_place_envs": 0.10,
    "rel_straight_envs": 0.15,
    "lane_speed_frac": (0.5, 1.0),
    "turn_min_yaw": 0.3,
    "yaw_feasible_mu": 0.5,
    "yaw_ramp_frac": 0.8,
    "yaw_ramp_rate": 2.0,
    "yaw_stat_speed": 1.0,
}
HOLD = {"weight": 1.0, "std": 0.08, "cmd_eps": 0.05, "moving_min": 0.3}
YAW_CURRICULUM = {
    "cap_init": 1.0, "cap_max": 2.0, "cap_step": 0.25,
    "max_rel_err": 0.25, "max_hold_abs": 0.05, "min_steps": 2000,
}
LAT_RANGE = (-0.3, 0.3)


def apply_yaw(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``cfg`` must already have ``apply_mid`` applied."""
    if play:  # play keeps its fixed commands and no curriculum (as apply_v2)
        return cfg

    twist = cfg.commands["twist"]
    assert twist.track_episodes and twist.track_atcap_err, "apply_v2 / apply_mid first"
    for k, v in LANES.items():
        setattr(twist, k, v)
    twist.track_yaw_stats = True
    twist.track_atcap_yaw = True
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, **SPEED_PARAMS}
    twist.ranges.lin_vel_x = (-min(CAP, speed.params["reverse_max"]), CAP)
    twist.ranges.lin_vel_y = LAT_RANGE
    twist.ranges.ang_vel_z = (-YAW_CURRICULUM["cap_init"], YAW_CURRICULUM["cap_init"])

    cfg.rewards["track_ang_vel_z_hold"] = RewardTermCfg(
        func=xr.track_ang_vel_z_hold_exp,
        weight=HOLD["weight"],
        params={"command_name": "twist", **{k: v for k, v in HOLD.items() if k != "weight"}},
    )
    cfg.curriculum["yaw_levels"] = CurriculumTermCfg(
        func=yaw_from_tracking,
        params={"command_name": "twist", **YAW_CURRICULUM},
    )
    return cfg
