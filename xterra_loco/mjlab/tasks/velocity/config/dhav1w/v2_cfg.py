"""Opt-in "V2" changes on top of the tracking speed curriculum (Batch A).

``apply_v2(cfg)`` takes a cfg that ``apply_tracking_curriculum`` already built
and changes only rewards, the speed decision and terminations. Observations,
actions, the network and every hardware-coupled value are untouched, so a
``-SpeedCurr`` checkpoint warm-starts into the matching ``-SpeedCurr-V2`` task
and ``deploy.yaml`` / ``agent.yaml`` describe the same contract as before.

A1  ``directional_progress`` pays at most 1.05 x |cmd_xy|: driving faster than
    commanded no longer out-earns tracking (measured: 1.0 m/s command ->
    1.55 m/s; 1.5 -> 2.44).
A2  Speed decision: only at-cap episodes SPAWNED in the flat column count
    (column tagged at episode start), and raising also needs the mean
    |cmd_x - v_x| over the dash (after a 1 s standing-start transient) below
    0.35 m/s. Obstacles and drops no longer inflate the fall rate, and a good
    relative score can no longer push the cap past the real speed.
A4  ``fell_over``: mjlab ``bad_orientation`` at 70 deg total tilt -- the
    README's "70 deg pitch/roll = fall = run over".
A5  Yaw: ``track_ang_vel_z`` std fixed at 0.5 (at <= 0.25 a 1 rad/s error pays
    ~e^-16, i.e. no gradient), plus ``track_ang_vel_z_lin`` (weight 0.5), a
    command-relative linear term ramped in below 0.3 rad/s so a robot that does
    not turn earns little and the term is continuous at zero command.
Cap starts at 1.0 m/s (warm starts from a -SpeedCurr policy already hold it;
the gate lowers it again if not). A3 (terrain levels kept on --resume) lives in
the runner and applies to every task.
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import TerminationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

V2_SPEED_PARAMS = {
    "cap_init": 1.0,
    "exam_terrains": ("flat",),
    "max_abs_err_up": 0.35,
}
PROGRESS_CMD_CAP_FACTOR = 1.05
YAW_STD = 0.5
YAW_LIN_WEIGHT = 0.5
YAW_LIN_FULL_CMD = 0.3
FALL_TILT_DEG = 70.0


def apply_v2(cfg: ManagerBasedRlEnvCfg, play: bool = False) -> ManagerBasedRlEnvCfg:
    if play:
        return cfg  # play keeps its fixed commands and no curriculum

    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg) and twist.track_episodes, (
        "apply_v2 goes on top of apply_tracking_curriculum"
    )
    twist.track_atcap_err = True
    twist.atcap_settle_s = 1.0

    speed = cfg.curriculum["speed_levels"]
    speed.params = {**speed.params, **V2_SPEED_PARAMS}
    cap0 = V2_SPEED_PARAMS["cap_init"]
    twist.ranges.lin_vel_x = (-min(cap0, speed.params["reverse_max"]), cap0)
    flat = cfg.scene.terrain.terrain_generator.sub_terrains
    assert all(t in flat for t in V2_SPEED_PARAMS["exam_terrains"]), list(flat)

    prog = cfg.rewards["directional_progress"]
    prog.params = {**prog.params, "cmd_cap_factor": PROGRESS_CMD_CAP_FACTOR}

    yaw = cfg.rewards["track_ang_vel_z"]
    yaw.params = {**yaw.params, "std_min": YAW_STD, "std_max": YAW_STD}
    cfg.rewards["track_ang_vel_z_lin"] = RewardTermCfg(
        func=xr.track_ang_vel_z_lin_scaled,
        weight=YAW_LIN_WEIGHT,
        params={"command_name": "twist", "full_cmd": YAW_LIN_FULL_CMD},
    )

    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=envs_mdp.bad_orientation,
        params={"limit_angle": math.radians(FALL_TILT_DEG)},
    )
    return cfg
