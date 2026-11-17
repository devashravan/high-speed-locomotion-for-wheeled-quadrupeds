"""dhav1w split-head VPIES ladder, stage 1 / Phase 1b: hold heading on locked
wheels, without giving up Phase 1's speed or pose tracking.

Builds on :func:`.phase1_env_cfg_split_vpies.dhav1w_phase1_split_vpies_env_cfg`
and changes only commands, two reward settings and the curriculum, so the
network is unchanged. Warm-start from Phase 1 (run 2026-11-17_03-52-53,
``model_4500.pt``, the raw checkpoint) with the ``wheels_locked=True`` runner
cfg at std cap 0.4.

What the policy can fix. The actor has no heading sensor: it sees the gyro's
yaw rate over its 50-frame (1 s) history. It can cancel a yaw-RATE bias and
undo a heading kick it made in the last second; heading lost earlier is for
an outer loop (operator, evaluator). model_4500 in plain MuJoCo:
  - A 0.5-1.6 deg heading kick in the first ~0.5 s from a standing start
    (the gated mirror bias picking the first diagonal), then a straight line
    at that angle.
  - A yaw-rate bias under noise, payload and rough ground: +3 to +9 deg per
    9 s with obs noise, 87 deg in 15 s with 10 kg and a (5, 5, 10) cm COM
    shift, +5 to +24 deg per 10 s on 8 cm bumps.
Phase 1 sent 20 % of envs straight (``rel_forward_envs`` 0.2, inherited) and
drew wz from +-1.5 rad/s for the rest; the yaw kernel's width scales with
the command (a 0.1 rad/s error on a 1 rad/s turn costs 6 %), its floor of
0.1 rad/s let a zero-yaw command drift for 22 % of the term, and
``heading_hold`` (-0.5, only for |wz_cmd| <= 0.35) cost ~0.03/s.

Commands
  - Straight lane 20 -> 40 %: mjlab's forward-only commands
    (``rel_forward_envs``: vx >= 0, vy = wz = 0 exactly, the at-cap lane
    included). The evaluation dash is straight, and so is the drift.
Rewards (everything else as Phase 1)
  - ``heading_hold`` -0.5 -> -3: the heading error since the last resample
    (clipped at 0.5 rad) integrates a small rate bias into a growing signal,
    and charges the start kick, which the policy can see in its history.
  - ``track_ang_vel_z`` ``std_min`` 0.1 -> 0.05 rad/s: on a zero yaw command
    a 0.05 rad/s error costs 63 % of the term instead of 22 %. Turning
    commands keep their width (k |wz|).
Curriculum
  - Starts where model_4500 was (a warm start otherwise drops every cap to
    0.5 m/s): flat 3.3, uneven 2.7, blocks 1.1, hurdles 1.4 m/s. Terrain
    rows restart at 0.
  - Randomisation at full strength from step 0 (no payload hold or ramp, no
    push ramp, friction floor at 0.04): the donor trained under all of it.
Watch: heading drift in plain-MuJoCo evals (start kick, obs noise, payload)
against model_4500, and no regression in flat 3 / 3.5 m/s speed, peak pitch
and roll, bars, blocks and pushes.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .phase1_env_cfg_split_vpies import dhav1w_phase1_split_vpies_env_cfg

# ---- commands ----
_STRAIGHT_ENVS = 0.4  # forward-only: vx >= 0, vy = wz = 0; Phase 1: 0.2

# ---- rewards ----
_HEADING_HOLD_WEIGHT = -3.0  # Phase 1: -0.5
_YAW_STD_MIN = 0.05  # rad/s, track_ang_vel_z only; Phase 1: 0.1

# ---- curriculum ----
# Caps at model_4500 (run 2026-11-17_03-52-53, rounded down).
_START_CAPS = {"flat": 3.3, "uneven": 2.7, "blocks": 1.1, "hurdles": 1.4}


def dhav1w_phase1b_split_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_split_vpies_env_cfg(play=play)

    # ================= rewards =================
    cfg.rewards["heading_hold"].weight = _HEADING_HOLD_WEIGHT
    yaw = cfg.rewards["track_ang_vel_z"]
    yaw.params = {**yaw.params, "std_min": _YAW_STD_MIN}

    if play:
        return cfg

    # ================= commands: straight lane =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.rel_forward_envs = _STRAIGHT_ENVS

    # ================= curriculum: start where the donor was =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["start_cap_by_column"] = dict(_START_CAPS)

    # Randomisation at full strength: each schedule's end value, then drop it.
    payload = cfg.curriculum.pop("payload")
    assert payload is not None
    cfg.events["payload"].params["envelope"] = 1.0
    push = cfg.curriculum.pop("push_ramp").params
    cfg.events[push["event_name"]].params[push["param_name"]] = tuple(push["full_range"])
    floor = cfg.curriculum.pop("friction_floor").params
    friction = cfg.events[floor["event_name"]].params
    friction["ranges"] = (float(floor["end_floor"]), float(friction["ranges"][1]))

    return cfg
