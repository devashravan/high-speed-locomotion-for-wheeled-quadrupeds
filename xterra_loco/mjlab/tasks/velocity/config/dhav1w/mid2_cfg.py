"""Opt-in "Mid2" stage (``-V2-Mid2`` tasks): V2-Mid with posture + heading fixes.

Course videos (V2-Mid 1499) showed the hips splaying wide and the trunk
sitting on block clusters; the eval showed straight-dash heading drift. V2-Yaw
(narrow yaw-rate reward, turn lanes, yaw curriculum) made both worse, so none
of it is used here. Applied on top of V2-Mid (``apply_mid``); terrain, climbing
rewards, obs, actions and network are unchanged, so V2-Mid AND V2-Yaw
checkpoints both RESUME here.

M2-1  ``joint_deviation_hip`` -0.25 -> -0.5: L1 on the hip abduction joints
      from default, i.e. legs moving outward OR inward both cost more.
M2-2  ``off_direction`` -0.5 -> -1.0: penalises world-frame velocity sideways
      to the COMMANDED heading (which turns only by the commanded yaw rate), so
      a heading drift on a straight dash costs ~ v*sin(error); pushes average
      out. Also penalises sliding sideways off obstacles.
M2-3  Speed decisions need >= 240 flat at-cap episodes (V2-Mid: 120; a lucky
      125-episode exam raised V2-Mid to 3.25 m/s, where it became unstable).
M2-4  Speed cap SET to 3.0 m/s when this task first runs (also on a resume
      from a checkpoint at 3.25), then raised by 0.25 only by the exam.
Logged only (no reward): ``Episode_Metrics/two_plus_airborne`` = fraction of
time >= 2 wheels are off the ground together.
"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.metrics_manager import MetricsTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import step_metrics as sm

HIP_DEVIATION_WEIGHT = -0.5
OFF_DIRECTION_WEIGHT = -1.0
CAP = 3.0
SPEED_PARAMS = {"cap_init": CAP, "cap_override": CAP, "min_episodes": 240}


def apply_mid2(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    """``cfg`` must already have ``apply_mid`` applied."""
    if play:  # play keeps its fixed commands and no curriculum (as apply_v2)
        return cfg
    cfg.rewards["joint_deviation_hip"].weight = HIP_DEVIATION_WEIGHT
    cfg.rewards["off_direction"].weight = OFF_DIRECTION_WEIGHT
    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, **SPEED_PARAMS}
    twist = cfg.commands["twist"]
    twist.ranges.lin_vel_x = (-min(CAP, speed.params["reverse_max"]), CAP)
    cfg.metrics = dict(cfg.metrics)
    cfg.metrics["two_plus_airborne"] = MetricsTermCfg(func=sm.two_plus_airborne)
    return cfg
