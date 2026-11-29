"""dhav1w split-head ladder, stage 2 / Phase 3: wheels unlocked, the
wheels carry the forward command up to the split speed and the legs add the
rest, up to 6.5 m/s.

Builds on :func:`.phase2_env_cfg_split_head.dhav1w_phase2_split_head_env_cfg`
(everything as Phase 2 unless listed: its fixed reward weights, hip splay
term, braking-only landing impulse, heading_hold -4 with max_err 1.0,
payload and pushes at full from iteration 0, the launch lane,
``command_stall`` and the speed judge's growing settle). Train with
:func:`.split_head_rl_cfg.dhav1w_split_head_unlocked_ppo_runner_cfg`
(entropy 0, std cap 0.35), warm-started from Phase 2 run
2026-11-29_14-40-30, ``model_1000.pt`` (flat, clean MuJoCo with stage-1
wheels: no falls; 0.95 / 1.84 / 2.85 m/s at 1 / 2 / 3 m/s commands, vx RMS
error 0.05 m/s; slow to reach 3.5 m/s, above its trained caps. Later
checkpoints lost speed: model_1500 stalled at 0.2 m/s on a 3.5 m/s
command).

The split (``rl/split_head.py``, ``split_head_rl_cfg.py``): the wheels
take min(|vx|, 32 rad/s x R = 2.75 m/s) through the skid-steer feed-forward
plus the wheel head, and turn the robot; the leg head is commanded the rest
of vx and all of vy. Below 2.75 m/s the legs are told 0 and hold their stance
on rolling wheels.

Wheels
  - Phase 2's ``wheel_lock`` (frictionloss 1.0-2.5 N m) and
    ``wheel_motor_off`` (wheel kd 0) events are removed, play included. The
    robot model and the wheel motor are the hardware's.
Events
  - Wheel friction 0.3-1.2 per episode (Phase 1-2: 0.3-1.5).
Simulation
  - 15 s episodes (base 25 s): tiles are 200 m, so a run from the centre
    reaches the tile edge after 100 m, ~15 s at 6.5 m/s.
  - Speed-cap cooldown 375 policy steps, half a 15 s episode (base: 625, half
    of 25 s; 625 is longer than the whole episode here).
Commands
  - Forward: the curriculum's cap up to 6.5 m/s on flat and uneven (column
    fraction 1.0), a ceiling, not a promise.
  - Obstacle ceiling blocks 2.0 -> 4.5 m/s: with the wheels locked it
    already reached 2.0. Above the split speed the
    legs get a share and the gait terms open, which obstacles need. Rows
    still promote from 1.2 m/s (Phase 1's ``row_promote_cap_by_column``),
    so obstacle height climbs apart from the speed.
  - Turn-priority lane (``rel_turn_envs`` 0.15 per resample): Phase 1's
    ``max_turn_accel`` 3 m/s^2 clamps every yaw command to 3 / |vx| (0.6
    rad/s at 5 m/s), so a command like (5, 0, 1) was never trained and the
    policy kept vx and under-turned. In the lane, a moving env with |vx|
    above 2 m/s (3 / 1.5 rad/s) keeps a yaw from 3 / |vx| to 1.5 rad/s, and
    forward is scored at min(|vx|, 3 / |wz|): (5, 0, 1) and (6, 0, 1) at
    3 m/s and 1 rad/s. Yaw is scored as commanded. 3 m/s^2 is mu g at the
    lowest friction (0.3); the standing robot tips sideways at about
    5.5 m/s^2 (CoM 0.35 m up, wheels 0.198 m either side). Never certifies.
Rewards (everything else as Phase 2)
  - Gait terms (``trot_gait``, ``wheel_air_time``, ``swing_clearance``) gated
    on the legs' share of the command, ||(max(|vx| - 2.75, 0), vy)||
    (``gate_on="legs"``), open from 0.1 to 0.3 m/s. On any motion command
    (Phase 1-2) they would pay a trot on rolling wheels at 2 m/s. Yaw is left
    out: the wheels turn the robot.
  - ``swing_clearance`` keeps Phase 1-2's 5 cm cap at every speed: lift
    is measured over the ground under the axle, so stepping onto a block
    reads as the block's height, and blocks run to 4.5 m/s here. On flat a
    3 cm cap at speed would change ~0.05/s.
  - Stall (``_wheel_stall_state``): a wheel grounded for 0.1 s with its axle
    moving forward at under 30 % of a settled |vx| command (> 0.3 m/s),
    settled by the command's own growing settle (a fixed 1 s marked all four
    wheels stalled while launching to more than ~4.7 m/s at 1.4 m/s^2). The
    swing terms pay a swing that lifted off within 0.5 s of its wheel's
    stall in full whatever the gate, and ``wheel_stall`` charges -0.5 per
    stalled wheel per second, so lifting is the cheap way out over a block
    edge.
  - ``leg_contact`` -5 (base -1): a hip, thigh or calf on the ground. In
    plain MuJoCo, model_1000 on 15 cm blocks (18 runs, stage-1 wheels) fell
    in 6; each roll-over began with a hip, a calf or the trunk's front
    corner catching a block, and its self-contacts (a thigh on the trunk, a
    rear wheel on the other rear leg) came during the roll. In training the
    ``self_collision`` termination fires before the 70 deg tilt, so these
    count as self-collisions. On flat, uneven, turns, pushes and mu 0.3 it
    had no self-contact (2.4 cm closest).
  - ``lift_limb_on_face_contact`` +1.5 (go2 parity; the wff VPIES Phase 2
    weight): on a step where a wheel's terrain force is horizontal-dominant
    (> 10 N and above the vertical part: a block face or edge), its axle's
    upward speed relative to the trunk, up to 0.5 m/s. The actor is blind, so
    lifting on contact is its only way over a block it did not see. Stall bar
    = the command (frac 1.0): the robot only has to be short of its command,
    so it pays during a 3-4 m/s hit, before the trunk slows (the wff VPIES
    bar, 0.7 x cmd clipped at 1.5 m/s, opens only once the robot is nearly
    stuck). In run 2026-11-29_21-29-53 ``leg_contact`` -5 had no visible
    effect on block roll-overs (self_collision 0.34, fell_over 0.18 per
    iteration). Only wheel contacts are seen; a hip, calf or trunk catch is
    not. Without riser_lift / riser_push / pair_double_lift / terrain_rise.
  - Kept from Phase 2: ``wheel_contact_slip`` -2, ``wheel_landing_impulse``
    -0.02 (braking only), ``wheel_landing_approach_slip`` -3 (on a rolling
    wheel they price landing with the rim speed not matched to the ground),
    ``heading_hold`` -4 (the donor's critic, with the heading error, was
    trained on it). Now live: the base's ``wheel_action_rate`` -0.01 and
    ``wheel_action_smoothness`` -0.005 (0 on locked wheels).
  - Forward tracking k stays 0.3: the wheel head starts from zero, and a
    sharper kernel gives it a weak signal early on.
Curriculum
  - ``speed_terrain_levels``, target 6.5. Every cap restarts at 0.5 m/s
    (Phase 2's ``start_cap_by_column`` is dropped), so the wheel head learns
    to roll before the legs rejoin above 2.75 m/s.
  - Speed caps judged as in Phase 2, after its growing settle (0.5 s +
    speed step / 1.4 m/s^2, at most 3 s), with the base's absolute bars
    back (Phase 1 removed them): no raise unless the mean error is under
    0.35 m/s, a drop whenever it is over 0.5 m/s. The relative test loosens
    with speed (12 % of 6 m/s is 0.72 m/s): in Phase 3 run
    2026-11-29_18-50-13 the flat cap reached 6.4 m/s while the robot ran
    ~5.4 (rel_err 0.16, between the 0.12 raise and 0.20 drop bars).
  - Fall gate 7 % up / 19 % down per episode (Phase 1-2: 12 / 30 %, set for
    25 s episodes). At the same falls per second a fraction p over 25 s is
    1 - (1 - p)^(15/25) over 15 s, so Phase 1's gate held over to 15 s
    episodes was looser. In run 2026-11-29_21-29-53 blocks fell in ~21 % of
    episodes, inside the old 12-30 % band, so their cap neither rose nor
    dropped.
  - At-cap lane commands are held to the episode's end (``atcap_hold``),
    so the judge sees steady running at the cap. Every other lane resamples
    as before, so speed changes on the move are still trained.
Watch: the flat cap past 5 m/s, stance rim speed against the axle (slip
under 0.2 m/s), rear-knee saturation in swing, legs stepping below 2.75 m/s
on flat, ``wheel_stall`` on blocks, yaw at cruise, ``Metrics/twist/launch_*``
once the wheels drive, ``self_collision`` terminations on blocks, and
``Metrics/twist/turn_*`` (turn_wz_frac_sum / turn_n near 1, turn_vx_frac_sum
/ turn_n near 1).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_split_head import with_speed_target
from .env_cfgs import AXLE_SITES
from .phase2_env_cfg_split_head import dhav1w_phase2_split_head_env_cfg
from .split_head_rl_cfg import dhav1w_split_head_unlocked_ppo_runner_cfg

# ---- split: the leg head's share of vx starts here (m/s), from the actor ----
_SPLIT_SPEED = dhav1w_split_head_unlocked_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- simulation ----
_EPISODE_LENGTH_S = 15.0
_CAP_COOLDOWN_STEPS = 375  # policy steps, half an episode at 50 Hz

# ---- commands and curriculum ----
_TARGET = 6.5  # m/s flat ceiling (uneven too)
_X_REVERSE = 1.0  # m/s, as Phase 1-2
_MAX_ABS_ERR_UP = 0.35  # m/s, the base's (Phase 1-2: off)
_MAX_ABS_ERR_DOWN = 0.50  # m/s, the base's (Phase 1-2: off)
_MAX_FALL_FRAC_UP = 0.07  # per 15 s episode; Phase 1-2: 0.12 per 25 s
_MIN_FALL_FRAC_DOWN = 0.19  # per 15 s episode; Phase 1-2: 0.30 per 25 s

# ---- events ----
_FRICTION = (0.3, 1.2)  # wheel mu per episode (Phase 1-2: 0.3-1.5)
_TRACK_K = 0.3  # as Phase 1-2
_OBSTACLE_SPEED_CAPS = {"blocks": 4.5}  # m/s ceiling; Phase 1-2: 2.0
_TURN_ENVS = 0.15  # turn-priority lane, chance per resample of an eligible env

# ---- rewards ----
_GAIT_TERMS = ("trot_gait", "wheel_air_time", "swing_clearance")
_SWING_TERMS = ("wheel_air_time", "swing_clearance")
_LEG_CONTACT_WEIGHT = -5.0  # base -1
_WHEEL_STALL_WEIGHT = -0.5  # per stalled wheel per second
_FACE_LIFT_WEIGHT = 1.5  # per m/s of axle lift on a face contact (wff VPIES Phase 2)
_FACE_LIFT_STALL_FRAC = 1.0  # stall bar = clip(frac x ||cmd_xy||, min, max)
_FACE_LIFT_STALL_BAR = (0.1, _TARGET)  # m/s
_STALL = {
    "contact_force": 10.0,  # N, grounded
    "min_cmd": 0.3,  # m/s of |vx|
    "min_ratio": 0.3,  # axle forward speed / |vx| below which the wheel is stuck
    "min_stall_s": 0.1,
    "window_s": 0.5,  # a lift-off this soon after a stall is paid in full
    "settle_s": None,  # the command's own settle (grows with the speed step)
}


def _stall_cfg() -> dict:
    return {
        "sensor_name": "wheels_ground_contact",
        "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
        "command_name": "twist",
        **_STALL,
    }


def dhav1w_phase3_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_head_env_cfg(play=play)

    # ================= wheels: unlocked =================
    cfg.events.pop("wheel_lock")
    cfg.events.pop("wheel_motor_off")

    # ================= simulation =================
    if not play:
        cfg.episode_length_s = _EPISODE_LENGTH_S

    # ================= rewards: gait on the legs' share, stall, leg strikes =================
    for name in _GAIT_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "gate_on": "legs", "split_speed": _SPLIT_SPEED}
    for name in _SWING_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "stall_cfg": _stall_cfg()}
    cfg.rewards["wheel_stall"] = RewardTermCfg(func=xr.wheel_stall, weight=_WHEEL_STALL_WEIGHT, params=_stall_cfg())
    cfg.rewards["leg_contact"].weight = _LEG_CONTACT_WEIGHT

    # ================= rewards: lift a wheel that hits a block face =================
    cfg.rewards["lift_limb_on_face_contact"] = RewardTermCfg(
        func=gpr.lift_limb_on_face_contact,
        weight=_FACE_LIFT_WEIGHT,
        params={
            "sensor_name": "wheels_ground_contact",
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "command_name": "twist",
            "projected_velocity_frac": _FACE_LIFT_STALL_FRAC,
            "projected_velocity_min": _FACE_LIFT_STALL_BAR[0],
            "projected_velocity_max": _FACE_LIFT_STALL_BAR[1],
        },
    )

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

    # Every cap restarts at 0.5 m/s: the wheel head learns to roll first.
    speed = cfg.curriculum["speed_terrain_levels"]
    speed.params = {k: v for k, v in speed.params.items() if k != "start_cap_by_column"}
    speed.params["cooldown_steps"] = _CAP_COOLDOWN_STEPS
    # Absolute bars: the relative test alone loosens with speed.
    speed.params["max_abs_err_up"] = _MAX_ABS_ERR_UP
    speed.params["max_abs_err_down"] = _MAX_ABS_ERR_DOWN
    # Fall gate rescaled from 25 s to 15 s episodes.
    speed.params["max_fall_frac_up"] = _MAX_FALL_FRAC_UP
    speed.params["min_fall_frac_down"] = _MIN_FALL_FRAC_DOWN
    # Narrower friction range.
    friction = cfg.events["foot_friction"]
    friction.params = {**friction.params, "ranges": _FRICTION}
    # At-cap commands last the episode, so the judge sees steady running.
    twist.atcap_hold = True
    # Yaw past the turn limit, forward scored at max_turn_accel / |wz|.
    twist.rel_turn_envs = _TURN_ENVS

    return cfg
