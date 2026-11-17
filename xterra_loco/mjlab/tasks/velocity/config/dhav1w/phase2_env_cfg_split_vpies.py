"""dhav1w split-head VPIES ladder, stage 2 / Phase 2: wheels unlocked, the
wheels carry the forward command up to the split speed and the legs add the
rest, up to 6.5 m/s.

Builds on :func:`.phase1_env_cfg_split_vpies.dhav1w_phase1_split_vpies_env_cfg`
(terrain, commands, events and rewards as Phase 1 unless listed). Train with
:func:`.split_vpies_unlocked_rl_cfg.dhav1w_split_vpies_unlocked_ppo_runner_cfg`,
warm-started from Phase 1 (run 2026-11-17_03-52-53, ``model_4500.pt``).

The split (``rl/split_vpies.py``): the wheels take min(|vx|, 34 rad/s x R =
2.92 m/s) through the skid-steer feed-forward plus the wheel head, and turn
the robot; the leg head is commanded the rest of vx and all of vy. Below
2.92 m/s the legs are told 0 and hold their stance on rolling wheels.

Wheels
  - Phase 1's ``wheel_lock`` event (frictionloss 14 N m) is removed, play
    included. The robot model is the hardware's.
Simulation
  - 8 s episodes (base 10 s): at 6.5 m/s a 10 s run covers ~60 m, past the
    50 m from tile centre to edge, onto the next column's tile.
Commands (Phase 1's lanes, lateral fade and turn-acceleration limit)
  - Forward: the curriculum's cap up to 6.5 m/s on flat (uneven 5.2). The
    legs carried 3.3-3.4 m/s alone in Phase 1, so ~6.2 m/s is the likely
    top; the curriculum stops where tracking or falls stop it.
  - Obstacle ceilings blocks 1.2 -> 2.0, hurdles 1.5 -> 2.5 m/s, both under
    the split speed (legs commanded 0 there). Their rows still promote from
    1.2 / 1.5 m/s, so obstacle height climbs as in Phase 1 while the speed
    may climb further.
Events
  - Phase 1's, unchanged: the warm start resets the step counter, so the
    payload hold and ramp, the push ramp and the friction floor schedule run
    again from iteration 0 (very low friction now also spins rolling wheels).
Rewards (everything else as Phase 1)
  - Gait terms (``trot_gait``, ``wheel_air_time``, ``swing_clearance``) gated
    on the legs' share of the command, ||(max(|vx| - 2.92, 0), vy)||
    (``gate_on="legs"``), open from 0.1 to 0.3 m/s. On any motion command
    (Phase 1) they would pay a trot on rolling wheels at 2 m/s. Yaw is left
    out: the wheels turn the robot.
  - Stall (``_wheel_stall_state``): a wheel grounded for 0.1 s with its axle
    moving forward at under 30 % of a settled |vx| command (> 0.3 m/s). The
    swing terms pay a swing that lifted off within 0.5 s of its wheel's
    stall in full whatever the gate, and ``wheel_stall`` charges -0.5 per
    stalled wheel per second, so lifting is the cheap way out: over a block
    or hurdle edge, and on ice, where all four wheels spin in place and a
    trot is what moves the robot.
  - ``heading_hold`` -0.5 -> -2: the wheel head can now correct yaw with a
    wheel speed difference; Phase 1b's -3 held the flat cap.
  - Now live: the base's ``wheel_action_rate`` -0.01 and
    ``wheel_action_smoothness`` -0.005 (0 on locked wheels).
Curriculum
  - Phase 1's ``speed_terrain_levels``, target 6.5. Every cap restarts at
    0.5 m/s, so the wheel head learns to roll before the legs rejoin above
    2.92 m/s. Obstacle rows promote from 1.2 / 1.5 m/s (above).
Watch: legs stepping below 2.92 m/s on flat, ``wheel_stall`` on blocks and
hurdles, where the flat cap stops, yaw at cruise (mirror bias 0).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_split_vpies import with_speed_target
from .env_cfgs import AXLE_SITES
from .phase1_env_cfg_split_vpies import dhav1w_phase1_split_vpies_env_cfg
from .split_vpies_unlocked_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg

# ---- split: the leg head's share of vx starts here (m/s), from the actor ----
_SPLIT_SPEED = dhav1w_split_vpies_unlocked_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- simulation ----
_EPISODE_LENGTH_S = 8.0

# ---- commands and curriculum ----
_TARGET = 6.5  # m/s flat ceiling
_X_REVERSE = 1.0  # m/s, as Phase 1
_TRACK_K = 0.3  # as Phase 1
_OBSTACLE_SPEED_CAPS = {"blocks": 2.0, "hurdles": 2.5}  # m/s ceilings; Phase 1: 1.2 / 1.5
# Rows promote once the cap reaches these (Phase 1's ceilings; uneven as Phase 1).
_ROW_PROMOTE_CAPS = {"uneven": 2.0, "blocks": 1.2, "hurdles": 1.5}

# ---- rewards ----
_GAIT_TERMS = ("trot_gait", "wheel_air_time", "swing_clearance")
_SWING_TERMS = ("wheel_air_time", "swing_clearance")
_HEADING_HOLD_WEIGHT = -2.0  # Phase 1: -0.5
_WHEEL_STALL_WEIGHT = -0.5  # per stalled wheel per second
_STALL = {
    "contact_force": 10.0,  # N, grounded
    "min_cmd": 0.3,  # m/s of |vx|
    "min_ratio": 0.3,  # axle forward speed / |vx| below which the wheel is stuck
    "min_stall_s": 0.1,
    "window_s": 0.5,  # a lift-off this soon after a stall is paid in full
    "settle_s": 1.0,  # s after a new command (as the base's speed check)
}


def _stall_cfg() -> dict:
    return {
        "sensor_name": "wheels_ground_contact",
        "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
        "command_name": "twist",
        **_STALL,
    }


def dhav1w_phase2_split_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase1_split_vpies_env_cfg(play=play)

    # ================= wheels: unlocked =================
    cfg.events.pop("wheel_lock")

    # ================= simulation =================
    if not play:
        cfg.episode_length_s = _EPISODE_LENGTH_S

    # ================= rewards =================
    for name in _GAIT_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "gate_on": "legs", "split_speed": _SPLIT_SPEED}
    for name in _SWING_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "stall_cfg": _stall_cfg()}
    cfg.rewards["wheel_stall"] = RewardTermCfg(func=xr.wheel_stall, weight=_WHEEL_STALL_WEIGHT, params=_stall_cfg())
    cfg.rewards["heading_hold"].weight = _HEADING_HOLD_WEIGHT

    # ================= commands and curriculum =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    if not play:
        # Before with_speed_target: it sizes the obstacle columns from these.
        twist.terrain_speed_caps = {**twist.terrain_speed_caps, **_OBSTACLE_SPEED_CAPS}
    with_speed_target(cfg, _TARGET, k=_TRACK_K)

    if play:
        # The trained envelope (the viser joystick sizes its sliders from it).
        twist.ranges.lin_vel_x = (-_X_REVERSE, _TARGET)
        return cfg

    params = cfg.curriculum["speed_terrain_levels"].params
    params["row_promote_cap_by_column"] = dict(_ROW_PROMOTE_CAPS)

    return cfg
