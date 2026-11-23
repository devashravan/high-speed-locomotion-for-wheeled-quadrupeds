"""dhav1w split-head VPIES ladder, stage 2 / Phase 2: wheels unlocked, the
wheels carry the forward command up to the split speed and the legs add the
rest, up to 6.5 m/s.

Builds on :func:`.phase1_env_cfg_split_vpies.dhav1w_phase1_split_vpies_env_cfg`
(terrain, commands, events and rewards as Phase 1 unless listed). Train with
:func:`.split_vpies_rl_cfg.dhav1w_split_vpies_unlocked_ppo_runner_cfg`,
warm-started from soft-lock Phase 1 (run 2026-11-22_00-43-26,
``model_4700.pt``: the best forward tracking of its evals; 5999 ran 10-14 %
short at every speed).

The split (``rl/split_vpies.py``, ``split_vpies_rl_cfg.py``): the
wheels take min(|vx|, 32 rad/s x R = 2.75 m/s) through the skid-steer
feed-forward plus the wheel head (targets soft-limited at 40 rad/s), and turn
the robot; the leg head is commanded the rest of vx and all of vy. Below
2.75 m/s the legs are told 0 and hold their stance on rolling wheels.

Wheels
  - Phase 1's ``wheel_lock`` event (the soft lock, 14 -> 3 N m) and its
    ``wheel_lock_ramp`` are removed, play included. The robot model is the
    hardware's.
Simulation
  - 8 s episodes (base 10 s): at 6.5 m/s a 10 s run covers ~60 m, past the
    50 m from tile centre to edge, onto the next column's tile.
Commands (Phase 1's lanes, lateral fade and turn-acceleration limit)
  - Forward: the curriculum's cap up to 6.5 m/s on flat (uneven 5.2), a
    ceiling, not a promise: the legs carried 3.3-3.4 m/s alone in Phase 1,
    so ~5.9 m/s is the likely top; the curriculum stops where tracking or
    falls stop it.
  - Obstacle ceilings blocks 1.2 -> 2.0, hurdles 1.5 -> 2.5 m/s, both under
    the split speed (legs commanded 0 there). Their rows still promote from
    1.2 / 1.5 m/s, so obstacle height climbs as in Phase 1 while the speed
    may climb further.
Events
  - Phase 1's, except wheel friction: U(0.3, 1.5) for the whole run, no
    floor schedule (Phase 1 lowered the floor to 0.04). Run
    2026-11-17_22-12-58: below mu ~0.3 the sampled commands (3 m/s^2 turns,
    standing-start dashes, 250 N push catches) are out of reach, those envs
    held the flat column's error above the promotion bar, and the flat cap
    fell from 5.3 to ~4.1 m/s as the floor went 0.12 -> 0.04.
  - The warm start resets the step counter, so the payload and push ramps run
    again. Phase 1 holds both off until iteration 600 while its trot forms;
    the warm-started policy already walks, so here they start at iteration 0:
    payload half -> full over 0-500, push force 0 -> full over 0-500.
Rewards (everything else as Phase 1)
  - Gait terms (``trot_gait``, ``wheel_air_time``, ``swing_clearance``) gated
    on the legs' share of the command, ||(max(|vx| - 2.75, 0), vy)||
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
  - Phase 1's weight ramps (``wheel_contact_slip_ramp``,
    ``heading_hold_ramp``, ``action_rate_ramp``, ``wheel_landing_*_ramp``)
    are removed: the warm start resets the step counter, so they would set
    the weights back to their start values and ramp them again. The weights
    are fixed at the values the donor ended Phase 1 with:
  - ``heading_hold`` -2: the wheel head can now correct yaw with a wheel
    speed difference; Phase 1b's -3 held the flat cap.
  - ``wheel_contact_slip`` -2: with the wheel-target limit at 40 rad/s the
    head can add stance torque, and the same room lets a lifted wheel spin
    past its axle speed and brake at touchdown (the 34 rad/s run without a
    limit: targets 40-43, wheels 35-38 rad/s). Slip prices it.
  - ``action_rate`` -0.04 (Phase 1's end; the base's is -0.08).
  - ``wheel_landing_impulse`` -0.02, ``wheel_landing_approach_slip`` -3: on a
    rolling wheel they price landing with the rim speed not matched to the
    ground, as on a locked one.
  - Now live: the base's ``wheel_action_rate`` -0.01 and
    ``wheel_action_smoothness`` -0.005 (0 on locked wheels).
Curriculum
  - Phase 1's ``speed_terrain_levels``, target 6.5. Every cap restarts at
    0.5 m/s, so the wheel head learns to roll before the legs rejoin above
    2.75 m/s. Obstacle rows promote from 1.2 / 1.5 m/s (above).
  - No ``friction_floor`` (above).
  - Speed caps judged on relative error alone (the base's absolute bars,
    0.35 m/s up / 0.5 m/s down, are off). Run 2026-11-18_22-16-01: the flat
    cap stopped at 4.8-5.1 m/s with a relative error of ~0.08 (passing)
    and an absolute one of 0.34-0.45 m/s, pooled over payload, pushes and
    friction, against the 0.35 bar, so commands above ~5.1 m/s were only
    probes and the policy slowed down above 5 m/s. Below ~3.5 m/s the
    relative test was already the stricter one, so this changes only the
    high speeds; a cap above what the robot can track still stops itself
    (relative error over 10 %).
Watch: the flat cap past 5.1 m/s, stance rim speed (~2.8 m/s) against the
axle (slip under 0.2 m/s), rear-knee saturation in swing, legs stepping
below 2.75 m/s on flat, ``wheel_stall`` on blocks and
hurdles, where the flat cap stops, yaw at cruise.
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
from .split_vpies_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg

# ---- split: the leg head's share of vx starts here (m/s), from the actor ----
_SPLIT_SPEED = dhav1w_split_vpies_unlocked_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- simulation ----
_EPISODE_LENGTH_S = 8.0

# ---- events ----
_FRICTION = (0.3, 1.5)  # wheel mu, whole run (Phase 1's floor went to 0.04)
# Payload and push ramps from iteration 0 (Phase 1 holds them to 600).
_STEPS_PER_ITER = 24  # rollout length of the split runner cfg
_PAYLOAD_HOLD_ITERS = 0
_PUSH_RAMP_ITERS = (0, 500)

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
# Phase 1's ramp end values, fixed (its ramps are removed, see the docstring).
_HEADING_HOLD_WEIGHT = -2.0
_CONTACT_SLIP_WEIGHT = -2.0
_ACTION_RATE_WEIGHT = -0.04
_LANDING_IMPULSE_WEIGHT = -0.02
_LANDING_APPROACH_WEIGHT = -3.0
_PHASE1_RAMPS = (
    "wheel_lock_ramp", "wheel_contact_slip_ramp", "heading_hold_ramp", "action_rate_ramp",
    "wheel_landing_impulse_ramp", "wheel_landing_approach_slip_ramp",
)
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
    for name in _PHASE1_RAMPS:
        cfg.curriculum.pop(name, None)  # play builds have no curricula

    # ================= simulation =================
    if not play:
        cfg.episode_length_s = _EPISODE_LENGTH_S

    # ================= events: friction without the low tail; payload and pushes from 0 =================
    if not play:
        cfg.curriculum.pop("friction_floor", None)  # gone from Phase 1 (soft-lock ladder)
        cfg.events["foot_friction"].params["ranges"] = _FRICTION
        cfg.curriculum["payload"].params["hold_steps"] = _PAYLOAD_HOLD_ITERS * _STEPS_PER_ITER
        push = cfg.curriculum["push_ramp"].params
        push["start_step"] = _PUSH_RAMP_ITERS[0] * _STEPS_PER_ITER
        push["end_step"] = _PUSH_RAMP_ITERS[1] * _STEPS_PER_ITER

    # ================= rewards =================
    for name in _GAIT_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "gate_on": "legs", "split_speed": _SPLIT_SPEED}
    for name in _SWING_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "stall_cfg": _stall_cfg()}
    cfg.rewards["wheel_stall"] = RewardTermCfg(func=xr.wheel_stall, weight=_WHEEL_STALL_WEIGHT, params=_stall_cfg())
    cfg.rewards["heading_hold"].weight = _HEADING_HOLD_WEIGHT
    cfg.rewards["wheel_contact_slip"].weight = _CONTACT_SLIP_WEIGHT
    cfg.rewards["action_rate"].weight = _ACTION_RATE_WEIGHT
    cfg.rewards["wheel_landing_impulse"].weight = _LANDING_IMPULSE_WEIGHT
    cfg.rewards["wheel_landing_approach_slip"].weight = _LANDING_APPROACH_WEIGHT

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
    # Relative error alone decides the speed caps (see the docstring).
    params["max_abs_err_up"] = None
    params["max_abs_err_down"] = None

    return cfg
