"""dhav1w split-head VPIES ladder, stage 2 / Phase 3: wheels unlocked, the
wheels carry the forward command up to the split speed and the legs add the
rest, up to 6.5 m/s.

Builds on :func:`.phase2_env_cfg_split_vpies.dhav1w_phase2_split_vpies_env_cfg`
(everything as Phase 2 unless listed: its fixed reward weights, hip splay
term, braking-only landing impulse, heading_hold -4 with max_err 1.0, and
payload and pushes at full from iteration 0). Train with
:func:`.split_vpies_rl_cfg.dhav1w_split_vpies_unlocked_ppo_runner_cfg`,
warm-started from Phase 2 run 2026-11-26_16-45-42, ``model_1700.pt`` (flat:
no falls in 19 runs, 2.90 / 3.25 m/s at 3.0 / 3.5 commands; the thigh on its
joint limit and the calf on its speed limit at 3.5, so the locked-wheel
top-speed phase was skipped).

The split (``rl/split_vpies.py``, ``split_vpies_rl_cfg.py``): the wheels
take min(|vx|, 32 rad/s x R = 2.75 m/s) through the skid-steer feed-forward
plus the wheel head, and turn the robot; the leg head is commanded the rest
of vx and all of vy. Below 2.75 m/s the legs are told 0 and hold their stance
on rolling wheels.

Wheels
  - Phase 2's ``wheel_lock`` event (frictionloss 3 N m) is removed, play
    included. The robot model is the hardware's.
Simulation
  - 8 s episodes (base 10 s): at 6.5 m/s a 10 s run covers ~60 m, past the
    50 m from tile centre to edge, onto the next column's tile.
Commands
  - Forward: the curriculum's cap up to 6.5 m/s on flat and uneven (column
    fraction 1.0), a ceiling, not a promise.
  - Obstacle ceilings blocks 2.0 -> 4.0, hurdles 2.5 -> 4.5 m/s: with the
    wheels locked both already reached 2.0 / 2.5. Above the split speed the
    legs get a share and the gait terms open, which obstacles need. Rows
    still promote from 1.2 / 1.5 m/s (Phase 1's ``row_promote_cap_by_column``),
    so obstacle height climbs apart from the speed.
Rewards (everything else as Phase 2)
  - Gait terms (``trot_gait``, ``wheel_air_time``, ``swing_clearance``) gated
    on the legs' share of the command, ||(max(|vx| - 2.75, 0), vy)||
    (``gate_on="legs"``), open from 0.1 to 0.3 m/s. On any motion command
    (Phase 1-2) they would pay a trot on rolling wheels at 2 m/s. Yaw is left
    out: the wheels turn the robot.
  - ``swing_clearance`` cap 5 cm up to 2.5 m/s, 3 cm from 3.0 m/s (rewarded
    |vx|, linear in between): less lift paid at speed, a smaller knee fold
    per stride, where the 50-frame Phase 2b donor's rear knees sat at their
    speed limit. Only stops paying for lift past 3 cm.
  - Stall (``_wheel_stall_state``): a wheel grounded for 0.1 s with its axle
    moving forward at under 30 % of a settled |vx| command (> 0.3 m/s). The
    swing terms pay a swing that lifted off within 0.5 s of its wheel's
    stall in full whatever the gate, and ``wheel_stall`` charges -0.5 per
    stalled wheel per second, so lifting is the cheap way out: over a block
    or hurdle edge, and on ice, where all four wheels spin in place and a
    trot is what moves the robot.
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
  - Speed caps judged on relative error alone (as Phase 1-2), from a settle
    that grows with each new command's speed step: 0.5 s + |cmd_xy - v_xy| /
    1.4 m/s^2, at most 3 s (base: a fixed 1.0 s). A 1 m/s step is scored
    after 1.2 s, a launch to 3.5 m/s or more after 3.0 s. 1.4 m/s^2: deleted
    run 2026-11-27_23-01-57 ``model_500`` (clean MuJoCo, flat, from standing)
    reached 90 % of 3.5 / 4.4 / 5.0 m/s in 2.1 / 2.9 / 3.4 s, 1.35-1.5 m/s^2.
    In the deleted Phase 3 runs the fixed 1.0 s scored the launch, and a
    fixed 2.5 s lifted the flat cap 5.4 -> 6.1.
  - At-cap lane commands (``rel_atcap_envs`` 0.25) are held to the episode's
    end (``atcap_hold``), not resampled every 4-5 s: an 8 s episode then
    gives the judge ~4.5-5 s of steady running at the cap. Every other lane
    resamples as before, so speed changes on the move are still trained.
Watch: the flat cap past 5 m/s, stance rim speed against the axle (slip
under 0.2 m/s), rear-knee saturation in swing, legs stepping below 2.75 m/s
on flat, ``wheel_stall`` on blocks and hurdles, yaw at cruise.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w import DHAV1W_WHEEL_RADIUS
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_split_vpies import with_speed_target
from .env_cfgs import AXLE_SITES
from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg
from .split_vpies_rl_cfg import dhav1w_split_vpies_unlocked_ppo_runner_cfg

# ---- split: the leg head's share of vx starts here (m/s), from the actor ----
_SPLIT_SPEED = dhav1w_split_vpies_unlocked_ppo_runner_cfg().actor.split_cap * DHAV1W_WHEEL_RADIUS

# ---- simulation ----
_EPISODE_LENGTH_S = 8.0

# ---- commands and curriculum ----
_TARGET = 6.5  # m/s flat ceiling (uneven too)
_X_REVERSE = 1.0  # m/s, as Phase 1-2
_TRACK_K = 0.3  # as Phase 1-2
_OBSTACLE_SPEED_CAPS = {"blocks": 4.0, "hurdles": 4.5}  # m/s ceilings; Phase 1-2: 2.0 / 2.5
_BAND_SETTLE_S = 0.5  # s, fixed part of the speed judge's settle (base 1.0)
_BAND_SETTLE_ACCEL = 1.4  # m/s^2, the settle grows by speed step / this
_BAND_SETTLE_MAX_S = 3.0  # s

# ---- rewards ----
_GAIT_TERMS = ("trot_gait", "wheel_air_time", "swing_clearance")
_SWING_TERMS = ("wheel_air_time", "swing_clearance")
_SWING_CLEARANCE_FAST_MAX = 0.03  # m, cap from _SWING_FAST_V1 (Phase 1-2 0.05)
_SWING_FAST_V0 = 2.5  # m/s: 0.05 m cap up to here
_SWING_FAST_V1 = 3.0  # m/s: 0.03 m cap from here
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


def dhav1w_phase3_split_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_env_cfg(play=play)

    # ================= wheels: unlocked =================
    cfg.events.pop("wheel_lock")

    # ================= simulation =================
    if not play:
        cfg.episode_length_s = _EPISODE_LENGTH_S

    # ================= rewards: gait on the legs' share, stall, lower lift at speed =================
    for name in _GAIT_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "gate_on": "legs", "split_speed": _SPLIT_SPEED}
    for name in _SWING_TERMS:
        term = cfg.rewards[name]
        term.params = {**term.params, "stall_cfg": _stall_cfg()}
    swing = cfg.rewards["swing_clearance"]
    swing.params = {
        **swing.params,
        "fast_max_height": _SWING_CLEARANCE_FAST_MAX,
        "fast_v0": _SWING_FAST_V0,
        "fast_v1": _SWING_FAST_V1,
    }
    cfg.rewards["wheel_stall"] = RewardTermCfg(func=xr.wheel_stall, weight=_WHEEL_STALL_WEIGHT, params=_stall_cfg())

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
    # The judge waits longer after bigger speed steps.
    twist.band_settle_s = _BAND_SETTLE_S
    twist.band_settle_accel = _BAND_SETTLE_ACCEL
    twist.band_settle_max_s = _BAND_SETTLE_MAX_S
    # At-cap commands last the episode, so the judge sees steady running.
    twist.atcap_hold = True

    return cfg
