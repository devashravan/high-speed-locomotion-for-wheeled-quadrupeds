"""dhav1w split-head ladder, stage 1 (soft-locked wheels) / Phase 1:
walk and run on held wheels, trot, under the problem statement's
randomisation, from scratch; the wheel lock softens from rigid to
12-29 N at the contact.

Builds on :func:`.base_env_cfg_split_head.dhav1w_base_split_head_env_cfg`
and changes only commands, events, rewards and curriculum settings, so the
base's network contract (actor, critic, label groups) is untouched and later
phases warm-start from this one. Train with the ``wheels_locked=True`` runner
cfg: the wheel head is frozen at 0, the whole forward command goes to the leg
head. Standalone: nothing is imported from the ``*_wff_vpies`` ladder.

Goal: the legs learn a trot and track as fast as they can, at least
3-3.5 m/s if the knee allows it (a 0.11 s swing at 3.5 m/s needs ~11 rad/s
of knee against its 9.5 rad/s no-load speed, so the thigh carries most of
the swing). Where the flat cap stops is what stage 2 needs from the wheels.

Wheels (the soft lock)
  - ``frictionloss`` on the four wheel joints, drawn at every reset, one
    value per env for its four wheels: 14 N m (the motor's stall torque, a
    rigid foot up to ~163 N at the contact) until iteration 800, then the
    range moves linearly to U(1.0, 2.5) N m by iteration 2800 and is held
    (``wheel_lock_ramp``). Rigid first, so a trot can be learned from
    scratch. The end range is the push torque a stage 2 stance wheel has
    left at 32 -> 37 rad/s (2.75-3.2 m/s) after its motor curve, joint
    losses and rolling resistance (12-29 N at the contact); past it the
    wheel turns. Drawn per env because the blind policy cannot know the
    budget, which in stage 2 depends on speed and load.
  - ``wheel_motor_off``: the wheel velocity loop's kd 0.5 -> 0 for the whole
    stage (``mdp.domain_randomization.actuator_damping``, run-time only, so
    ``deploy.yaml`` keeps 0.5). With its target at 0 it added 0.5 N m per
    rad/s on top of the lock whenever the wheel turned.
  - The stage 1 gait of run 2026-11-17_03-52-53 used -124 N braking and
    +59 N push on the rigid lock, which a rolling wheel cannot give (stage 2
    keeps ~14 N m of braking but its push falls with speed). Play holds
    1.75 N m, motor off. Stage 2 drops both events.
Commands
  - Forward: the curriculum's cap up to 3.5 m/s on flat and uneven, 2.0 on
    blocks (the last run held uneven at its 2.8 ceiling); reverse 1 m/s.
  - Lateral +-0.8 m/s, fading with forward speed to 30 % at 2.5 m/s.
  - Yaw +-1.5 rad/s with |vx * wz| <= 3 m/s^2 (0.86 rad/s at 3.5 m/s).
  - Lanes: 8 % standing as the base (5 % in run 2026-11-21_19-48-06 gave
    rough, jerky starts: starts and stops were rarely practised), 25 % at
    the cap, 16 % axis-only (pure lateral or pure yaw, 40-100 % of its
    range), 15 % probes above the cap. The axis-only share is drawn only
    from envs not already standing or at the cap, so 16 % is 12 % of the
    non-standing envs; the base's command modes split the rest 40 / 25 /
    15 / 8 % (vx only, vx + yaw, vx + lateral, all three). Run
    2026-11-22_00-43-26 (axis-only ~5 %, independent axes) tracked lateral
    18-22 % short and yaw ~29 % short. No over-cap lane (tried in that run,
    dropped with the restart).
Events (payload and pushes ramp in, see below; play keeps the nominal robot)
  - Payload: a 0-15 kg box on the trunk (20 % of envs unloaded), placed so
    the WHOLE robot's COM moves U(+-7 cm) in x / y and U(0, +14 cm) in z
    (the PDF's envelope); mass, COM and inertia exact. 15 kg, not 25: on
    locked wheels a trot carries the robot on two legs, and at 48 kg a
    stance leg peaks near ~470 N, past what the knee gives at mid-stride
    speed; 38 kg peaks near ~370 N.
  - Payload ramp (``payload_envelope``): no payload for the first 1200
    iterations (until the leg std floor is gone, rl cfg: 0.6 to 600, 0 at
    1200), then the mass bound and every shift start at half (7.5 kg,
    +-3.5 / +7 cm) and reach full 800 iterations later (2000). Run
    2026-11-29_01-39-32 started both ramps at 600, with the floor release,
    the landing ramps and heading_hold: falls peaked as they reached full
    (1000-1100) and every speed cap dropped.
  - Pushes 50-250 N for 0.1-0.2 s in a random horizontal direction, every
    3-6 s (PDF: 250 N for 0.1 s). ``push_ramp`` scales the force from 0 at
    iteration 1200 to full at 2000 (as the payload): a 250 N x 0.2 s push gives a locked-wheel
    robot ~2 m/s, which it can only answer by stepping.
  - Yaw moment +-1.5 N m per episode (0 in 30 % of envs).
  - Wheel friction U(0.3, 1.5), the same on all four wheels, re-drawn every
    reset. No slippery tail: below ~0.3 the sampled commands are out of
    reach (stage 2 run 2026-11-17_22-12-58), and at mu 0.04 a soft-locked
    wheel slides before it turns.
  - Encoder bias +-0.015 rad. Actuator delay and actor noise are inherited.
Rewards
  - Base terms changed here:
      ``action_rate`` -0.08 -> -0.01, ramped to -0.04 over iterations
      1200 -> 2800 (``action_rate_ramp``): it starts once the leg std floor
      is gone (rl cfg, 0.6 to 600, 0 at 1200), since mostly it prices the
      action noise, which the policy cannot lower while the floor holds it.
      End -0.04, not the base's -0.08: at -0.08 it was the largest penalty
      (-0.57/s against +1.35/s of track_lin_vel_x, run 2026-11-22_00-43-26),
      and the landing terms add ~-0.6 to -1.1/s; this keeps the total
      penalty about where it was. Phases 2 and 3 keep -0.04.
      ``smoothness``
      -0.04 -> -0.005: at the base weights from the start they mostly
      priced the exploration noise, so the first run cut its std and stood
      still; run 2026-11-21_19-48-06 left at -0.01 was jerky by 1900.
      ``base_height`` ``over_height_gain`` 1.0 (per m above the commanded
      height, on top of the square): in run 2026-11-21_19-48-06 the base
      rode ~3 cm high for ~0.005/s while the swing terms paid for the lift.
      ``track_lin_vel_x_lin`` 0.3 / scale 5 -> 1.0 / scale 1.5: the
      per-command exp kernel has no slope from standing still, so this is
      the only forward pull until the legs move.
      ``track_lin_vel_x`` 1 -> 2 and ``track_avg_lin_vel_xy`` 0.5 -> 1, both
      with the kernel factor k 0.4 -> 0.3 (std at 3 m/s 1.2 -> 0.9 m/s): the
      last run held the flat cap at 2.8 m/s on a 14 % error.
      ``track_lin_vel_y`` 1 -> 2, to match x's doubled kernel: with x at
      2 + 1 + 1 (kernel, linear, averaged xy) against y's 1 + 1, run
      2026-11-22_00-43-26 tracked |vy| > 0.6 m/s 18-22 % short. Later phases
      inherit it.
      ``flat_orientation`` -2.5 -> -5, ``ang_vel_xy`` -0.05 -> -0.1: roll
      swung +-3-5 deg per stride on flat and reached 18 deg on blocks.
      ``heading_hold`` -0.5, ramped to -2 (stage 2's weight, so the critic
      sees no jump at the unlock) over iterations 600 -> 1200
      (``heading_hold_ramp``): at full weight a weaving first gait sits at
      the 0.5 rad clip, which standing still avoids, so it waits for the
      trot, but not for the lock.
  - Gait, all gated on ANY motion command (``gate_on="moving"``, open from
    0.1 to 0.3 m/s, a turn counted at |wz| x 0.3 m), so pure lateral and
    pure yaw commands step too:
      ``trot_gait`` +1.5: diagonal support, both diagonals sharing air and
      contact times, full pay from 0.05 s of air.
      ``wheel_air_time`` +15 per s of swing past 0.05 s (up to 0.25 s), paid
      at touchdown. Phase-3's 0.12 s floor would pay nothing at 3 m/s.
      ``swing_clearance`` +12 per m of peak lift, capped at 5 cm (20 / 8 cm
      in run 2026-11-21_19-48-06 paid ~0.28/s for high swings and a high
      base).
  - Stance, both on 0.4 s averages so strides, lateral steps, turns and push
    catches are free (run 2026-11-16_15-46-19 drew the track in from
    0.395 m to 0.236 front / 0.174 rear and tucked the front wheels 8 cm
    back by iteration 1600; nothing priced it):
      ``axle_under_hip`` -5 (was -2): averaged wheel x > 4 cm off the hip.
      ``axle_track_width`` -5: averaged front / rear track width > 3 cm off
      0.395 m. A pair shifting sideways together (payload COM, turns) is
      free; a hip-pose term gated on the command was rejected: vy / wz are
      non-zero on almost every command here, and straight running uses the
      hips too (COM shift, push recovery).
  - ``wheel_contact_slip`` -0.5, ramped to -2 over iterations 800 -> 2800
    with the lock (``wheel_contact_slip_ramp``); run 2026-11-21_19-13-19 at
    -4 (and heading -2) from the start stood still to iteration 255 (trot
    ~0.005, std falling): the strict weights priced the first clumsy steps.
    End -2, not -4: lifting a leg is the cheapest way to cut grounded slip.
  - Landing, both 0 -> full over iterations 600 -> 1200
    (``wheel_landing_*_ramp``): ``wheel_landing_impulse`` -0.02 per N s of
    horizontal contact impulse in a wheel's first 40 ms of contact, and
    ``wheel_landing_approach_slip`` -3 per m/s of would-be contact-point
    speed of a descending wheel within 3 cm of the ground (full at contact).
    model_4700 of run 2026-11-22_00-43-26 landed with its contact point still
    sliding forward and took 0.3-0.75 N s of backward impulse per touchdown
    (~10 N of braking), which the load-weighted stance slip term barely saw.
    Contact-point sliding speed of the grounded
    wheels, from the wheel body's world rotation (which includes the
    calf's), so rolling (on the rim as the calf rotates, or the soft lock
    giving way) is not slip. Each wheel weighted by its load (clamp(F /
    100 N, 0, 1), ~110 N per stance wheel in a trot), 0.05 m/s dead zone.
    At -0.5 the last run slid ~0.5 m/s summed over its grounded wheels the
    whole run; with mu >= 0.3 and a 12-29 N lock a stroke inside the force
    budget has no reason to slide.
  - ``stance_contact_when_still`` -0.5: all four wheels down when standing.
  - ``joint_pos_penalty`` -0.3 (x3 standing): a light pose term; stiff
    stance terms would price the stride out.
  - No ``off_direction``: it reads the world direction that
    ``directional_progress`` stores on the env, a term this ladder doesn't
    use, so it returned 0 on every step (removed; the x / y kernels' 0.1 m/s
    ``std_min`` already prices drift off a pure-axis command).
  - ``command_overspeed`` -2 per m/s past the command (+0.1 m/s free).
  - Hardware: ``soft_landing`` -5e-4 (touchdown force, clamped at 600 N),
    ``ground_reaction_force_moving`` -2e-5 on excess over 300 N (a trot
    loads each stance leg about twice its share), ``joint_velocity_reserve``
    -0.5 (legs past 85 % of their no-load speed; the knee is the limit),
    ``joint_torque_rate`` -5e-8.
  - Not here: energy / CoT (a later phase), rolling-only terms, block
    stepping shaping (added if the blocks rows stall).
Curriculum
  - The base's ``speed_terrain_levels`` with target 3.5 and a fall gate of
    12 % up / 30 % down. ``fall_frac`` is per episode, so it grows with
    episode length: 6 / 15 % over the old 10 s episodes is about 14 / 33 %
    over 25 s at the same falls per second; 12 / 30 % is a little stricter.
    Caps judged on relative error: up below 12 %, down above 20 % (the
    base's 0.15 / 0.30 m/s absolute escapes kept, so low caps can move);
    no absolute bars (the last run's flat cap sat at 3.3 m/s with an
    absolute error of 0.37-0.38 against the 0.35 bar). Rows promote from
    2.0 (uneven), 1.2 (blocks) m/s, so obstacle height climbs
    as before while the speed may climb further.
  - ``payload`` envelope ramp, ``push_ramp``, ``wheel_lock_ramp``,
    ``wheel_contact_slip_ramp``, ``heading_hold_ramp``, ``action_rate_ramp``
    (above).
Watch: the flat cap (where legs-only speed stops), ``trot_gait``,
``wheel_air_time``, ``Episode_Termination/fell_over``,
``Curriculum/payload/envelope`` against the flat cap.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers import CurriculumTermCfg, EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import (
    event_range_ramp,
    payload_envelope,
    reward_weight_ramp,
)

from .base_env_cfg_split_head import dhav1w_base_split_head_env_cfg, with_speed_target
from .env_cfgs import AXLE_SITES, LEG_JOINT_NAMES, LEG_ORDER, WHEEL_JOINT_NAMES

_STEPS_PER_ITER = 24  # rollout length of the split runner cfg

# ---- wheels: the soft lock ----
_WHEEL_LOCK_START = 14.0  # N m, the wheel motor's stall torque: rigid
# N m per env (one value for its four wheels): a stage 2 stance wheel's push
# torque left at 32 -> 37 rad/s after its joint losses and rolling resistance.
_WHEEL_LOCK_END = (1.0, 2.5)
_WHEEL_LOCK_PLAY = 1.75  # N m, the middle of the end range
_WHEEL_LOCK_RAMP_ITERS = (800, 2800)  # trot learned by ~500
_WHEEL_MOTOR_KD = 0.0  # N m s/rad: the wheel velocity loop off for the whole stage
# Reward-weight ramp windows (iterations). Slip ramps with the lock; heading
# once the trot forms; action rate once the leg std floor is gone (rl cfg).
_CONTACT_SLIP_RAMP_ITERS = _WHEEL_LOCK_RAMP_ITERS
_HEADING_HOLD_RAMP_ITERS = (600, 1200)
_ACTION_RATE_RAMP_ITERS = (1200, 2800)

# ---- commands ----
_TARGET = 3.5  # m/s flat ceiling (uneven too)
_UNEVEN_FRAC = 1.0  # uneven ceiling / target (base 0.8)
_OBSTACLE_SPEED_CAPS = {"blocks": 2.0}  # m/s ceiling (base 1.2)
_X_REVERSE = 1.0  # m/s
_Y_MAX = 0.8  # m/s
_LATERAL_FADE_SPEED = 2.5  # m/s of vx at which the lateral cap is down to ...
_LATERAL_FADE_MIN_FRAC = 0.3  # ... this fraction
_WZ_MAX = 1.5  # rad/s
_MAX_TURN_ACCEL = 3.0  # m/s^2, |vx * wz|
_STANDING_ENVS = 0.08  # as the base
_ATCAP_ENVS = 0.25
_AXIS_ONLY_ENVS = 0.16  # of the envs left after standing / at-cap: 12 % of the non-standing envs
_AXIS_ONLY_MIN_FRAC = 0.4
_PROBE_ENVS = 0.15

# ---- events ----
_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEG_ORDER)
_FRICTION = (0.3, 1.5)  # wheel mu, whole run
_ENCODER_BIAS = (-0.015, 0.015)
_PUSH_FORCE_N = (50.0, 250.0)  # full range; the push_ramp schedule scales it
_PUSH_RAMP_ITERS = (1200, 2000)  # no pushes before, full after
_PUSH_DURATION_S = (0.1, 0.2)
_PUSH_COOLDOWN_S = (3.0, 6.0)
_YAW_MOMENT_NM = (-1.5, 1.5)
_YAW_MOMENT_ZERO_FRAC = 0.3
# Payload: a box on top of the trunk.
_PAYLOAD_MASS = (0.0, 15.0)  # kg
_PAYLOAD_ZERO_FRAC = 0.2
# Shift of the WHOLE robot's COM the payload is placed to produce [m] (PDF).
_PAYLOAD_COM_SHIFT_XY = (-0.07, 0.07)
_PAYLOAD_COM_SHIFT_Z = (0.0, 0.14)
# Where the box may sit, base frame [m]: on top of the trunk (top at +0.057,
# box half-height 0.05), within reach of its mounts.
_PAYLOAD_POS_MIN = (-0.30, -0.25, 0.11)
_PAYLOAD_POS_MAX = (0.30, 0.25, 0.40)
_PAYLOAD_HALF_SIZE = (0.10, 0.08, 0.05)  # m, eval_scenario_dhav1w.py's box
# The nominal robot at its default stance, base frame: the shift's reference.
_ROBOT_MASS = 22.914  # kg
_ROBOT_COM = (-0.031, 0.0, -0.086)  # m
_PAYLOAD_HOLD_ITERS = 1200  # no payload before the ramp
_PAYLOAD_ENVELOPE_START = 0.5
_PAYLOAD_RAMP_ITERS = 800

# ---- rewards: base-term overrides (exploration and forward pull) ----
# Random leg noise is what these two mostly price (at std 0.47 noise alone
# costs ~-0.4/s each); a deliberate 2 Hz trot costs ~0.06/s. At the base's
# -0.08 / -0.04 they drove the std down instead of pricing out steps.
_ACTION_RATE_WEIGHT = (-0.01, -0.04)  # start, end (half the base's -0.08)
_SMOOTHNESS_WEIGHT = -0.005
# The per-command exp kernel pays ~0.002 standing on ANY forward command (its
# std scales with the command), so it has no slope from standing still. The
# base's linear term (0.3, scale 5) pulled 0.06/s per m/s; this pulls 0.67.
_TRACK_X_LIN_WEIGHT = 1.0
_TRACK_X_LIN_SCALE = 1.5  # m/s
# Speed tracking: run 2026-11-16_19-10-23 held the flat cap at 2.8 m/s with a
# 14 % error (the cap rises below 10 %). At k 0.4 the forward kernel's std at
# 3 m/s is 1.2 m/s, paying 94 % at 0.3 m/s short; k 0.3 pays 90 % there and
# 76 % at 0.5 m/s short, and the weights double.
_TRACK_X_WEIGHT = 2.0  # base 1.0
_TRACK_AVG_XY_WEIGHT = 1.0  # base 0.5
_TRACK_Y_WEIGHT = 2.0  # base 1.0, as x
_TRACK_K = 0.3  # base 0.4: per-command std = k |cmd|, std_max = k x target
# Torso: roll swung +-3-5 deg per stride on flat and to 18 deg on blocks.
_FLAT_ORIENTATION_WEIGHT = -5.0  # base -2.5
_ANG_VEL_XY_WEIGHT = -0.1  # base -0.05
# Ramped over _HEADING_HOLD_RAMP_ITERS: light while the gait forms.
_HEADING_HOLD_WEIGHT = (-0.5, -2.0)  # start (the base's), end (stage 2's)
_OVER_HEIGHT_GAIN = 1.0  # base_height: per m above the commanded height

# ---- rewards: gait ----
_GAIT_GATE = {"v0": 0.1, "v1": 0.3, "gate_on": "moving"}
_TROT_GAIT_WEIGHT = 1.5
_TROT_MIN_AIR = 0.05  # s of swing for full trot pay
_WHEEL_AIR_TIME_WEIGHT = 15.0  # per s of swing past the floor, per touchdown
_WHEEL_AIR_TIME_MIN = 0.05  # s
_WHEEL_AIR_TIME_MAX = 0.25  # s
_SWING_CLEARANCE_WEIGHT = 12.0  # per m of peak lift, per touchdown
_SWING_CLEARANCE_MAX = 0.05  # m
_AXLE_NOMINAL_X = (0.2291, 0.2291, -0.3077, -0.3077)  # m, FL FR RL RR, default pose
# At -2 the first run's front wheels drifted 8 cm back under the body for
# ~0.16/s; -5 makes that ~0.4/s.
_AXLE_UNDER_HIP_WEIGHT = -5.0  # per m of drift past the band
_AXLE_UNDER_HIP_BAND = 0.04  # m, on the averaged x
_AXLE_UNDER_HIP_TAU = 0.4  # s
# Track width (y_left - y_right, base frame), front and rear, at the default
# pose. The first run drew it in to 0.236 / 0.174 m at 3 m/s (-1.6/s at -5).
_TRACK_WIDTH_NOMINAL = (0.3952, 0.3952)  # m
_TRACK_WIDTH_WEIGHT = -5.0  # per m of averaged width error past the band
_TRACK_WIDTH_BAND = 0.03  # m
_TRACK_WIDTH_TAU = 0.4  # s
# ---- rewards: other ----
_CONTACT_FORCE = 10.0  # N, a wheel counts as grounded
_CONTACT_SLIP_WEIGHT = (-0.5, -2.0)  # per m/s of load-weighted sliding: start, end
_CONTACT_SLIP_LOAD_REF = 100.0  # N, a wheel at this load counts fully
_CONTACT_SLIP_DEAD_ZONE = 0.05  # m/s
# Landing: model_4700 of run 2026-11-22_00-43-26 (plain MuJoCo, lock 3 N m,
# noise on) landed with its contact point still sliding (0.07-0.43 m/s mean,
# p90 up to 0.9) and took 0.26-0.75 N s of backward impulse per touchdown;
# stance after 40 ms slid ~0.01 m/s. Raw rates there: impulse 19-28 N s/s,
# approach 0.10-0.15 / s, so these weights cost ~-0.3 to -0.55/s each, the
# size of wheel_contact_slip (-0.43/s at the end of that run).
_LANDING_IMPULSE_WEIGHT = (0.0, -0.02)  # per N s of horizontal landing impulse: start, end
_LANDING_WINDOW = 0.04  # s of contact counted as landing
_LANDING_MAX_FORCE = 400.0  # N, per wheel, step mean
_LANDING_APPROACH_WEIGHT = (0.0, -3.0)  # per m/s of would-be contact-point speed: start, end
_LANDING_APPROACH_HEIGHT = 0.03  # m of lift where the approach term starts
# Off while the trot forms (a robot that never lands pays nothing, as the
# strict slip weights that stalled run 2026-11-21_19-13-19), full by the end
# of the leg std floor's release.
_LANDING_RAMP_ITERS = (600, 1200)
_STANCE_STILL_WEIGHT = -0.5
_POSE_WEIGHT = -0.3
_COMMAND_OVERSPEED_WEIGHT = -2.0
_SOFT_LANDING_WEIGHT = -5.0e-4
_SOFT_LANDING_MAX_FORCE = 600.0  # N
_GRF_WEIGHT = -2.0e-5
_GRF_REFERENCE = 300.0  # N
_GRF_MAX_EXCESS = 300.0  # N
_JOINT_VEL_RESERVE_WEIGHT = -0.5
_JOINT_VEL_RESERVE_U0 = 0.85
_TORQUE_RATE_WEIGHT = -5.0e-8

# ---- curriculum ----
_MAX_FALL_FRAC_UP = 0.12  # per 25 s episode (see the docstring)
_MIN_FALL_FRAC_DOWN = 0.30
_PROMOTE_ERR = 0.12  # relative; base 0.10 (demote stays at the base's 0.20)
# Rows promote once the column's cap reaches these (the previous ceilings).
_ROW_PROMOTE_CAPS = {"uneven": 2.0, "blocks": 1.2}


def _phase1_split_head_rewards() -> dict[str, RewardTermCfg]:
    """Phase 1 additions to the base's core set."""
    R = RewardTermCfg
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    wheel_bodies = SceneEntityCfg(
        "robot", body_names=tuple(f"{leg}_wheel" for leg in LEG_ORDER), preserve_order=True
    )
    legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES)
    return {
        # ---- gait: a trot on any motion command ----
        "trot_gait": R(
            func=xr.trot_gait,
            weight=_TROT_GAIT_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "min_air": _TROT_MIN_AIR,
                **_GAIT_GATE,
            },
        ),
        "wheel_air_time": R(
            func=xr.wheel_air_time,
            weight=_WHEEL_AIR_TIME_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "min_air": _WHEEL_AIR_TIME_MIN,
                "max_air": _WHEEL_AIR_TIME_MAX,
                **_GAIT_GATE,
            },
        ),
        "swing_clearance": R(
            func=xr.swing_clearance,
            weight=_SWING_CLEARANCE_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "height_sensor_name": "foot_terrain_patch",
                "site_cfg": axles,
                "command_name": "twist",
                "max_height": _SWING_CLEARANCE_MAX,
                **_GAIT_GATE,
            },
        ),
        "axle_under_hip": R(
            func=xr.axle_under_hip,
            weight=_AXLE_UNDER_HIP_WEIGHT,
            params={
                "site_cfg": axles,
                "nominal_x": _AXLE_NOMINAL_X,
                "band": _AXLE_UNDER_HIP_BAND,
                "tau": _AXLE_UNDER_HIP_TAU,
            },
        ),
        "axle_track_width": R(
            func=xr.axle_track_width,
            weight=_TRACK_WIDTH_WEIGHT,
            params={
                "site_cfg": axles,
                "nominal_width": _TRACK_WIDTH_NOMINAL,
                "band": _TRACK_WIDTH_BAND,
                "tau": _TRACK_WIDTH_TAU,
            },
        ),
        # Contact points sliding (the wheel body's rotation includes the
        # calf's, so a locked wheel rocking on its rim is not slip).
        "wheel_contact_slip": R(
            func=xr.wheel_contact_slip,
            weight=_CONTACT_SLIP_WEIGHT[0],
            params={
                "sensor_name": "wheels_ground_contact",
                "site_cfg": axles,
                "wheel_body_cfg": wheel_bodies,
                "contact_force": _CONTACT_FORCE,
                "load_ref": _CONTACT_SLIP_LOAD_REF,
                "dead_zone": _CONTACT_SLIP_DEAD_ZONE,
            },
        ),
        # Landing: the hit itself, and the approach just before it.
        "wheel_landing_impulse": R(
            func=xr.wheel_landing_impulse,
            weight=_LANDING_IMPULSE_WEIGHT[0],
            params={
                "sensor_name": "wheels_ground_contact",
                "landing_window": _LANDING_WINDOW,
                "max_force": _LANDING_MAX_FORCE,
            },
        ),
        "wheel_landing_approach_slip": R(
            func=xr.wheel_landing_approach_slip,
            weight=_LANDING_APPROACH_WEIGHT[0],
            params={
                "sensor_name": "wheels_ground_contact",
                "height_sensor_name": "foot_terrain_patch",
                "site_cfg": axles,
                "wheel_body_cfg": wheel_bodies,
                "max_height": _LANDING_APPROACH_HEIGHT,
                "contact_force": _CONTACT_FORCE,
            },
        ),
        # ---- standing and pose ----
        "stance_contact_when_still": R(
            func=xr.stance_contact_when_still,
            weight=_STANCE_STILL_WEIGHT,
            params={"sensor_name": "wheels_ground_contact", "command_name": "twist"},
        ),
        "joint_pos_penalty": R(
            func=xr.joint_pos_penalty,
            weight=_POSE_WEIGHT,
            params={
                "command_name": "twist",
                "asset_cfg": legs,
                "stand_still_scale": 3.0,
                "velocity_threshold": 0.1,
                "command_threshold": 0.1,
            },
        ),
        # ---- speed ----
        "command_overspeed": R(
            func=xr.command_overspeed,
            weight=_COMMAND_OVERSPEED_WEIGHT,
            params={"command_name": "twist", "v0": 0.1, "v1": 0.3, "allowance": 0.1},
        ),
        # ---- hardware ----
        "soft_landing": R(
            func=gpr.soft_landing,
            weight=_SOFT_LANDING_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.12,
                "max_force": _SOFT_LANDING_MAX_FORCE,
            },
        ),
        "ground_reaction_force_moving": R(
            func=xr.ground_reaction_force_when_moving,
            weight=_GRF_WEIGHT,
            params={
                "sensor_name": "wheels_ground_contact",
                "command_name": "twist",
                "command_threshold": 0.1,
                "reference_force": _GRF_REFERENCE,
                "max_excess": _GRF_MAX_EXCESS,
            },
        ),
        "joint_velocity_reserve": R(
            func=xr.joint_velocity_reserve,
            weight=_JOINT_VEL_RESERVE_WEIGHT,
            params={"u0": _JOINT_VEL_RESERVE_U0, "asset_cfg": legs},
        ),
        "joint_torque_rate": R(func=gpr.joint_torque_rate_l2, weight=_TORQUE_RATE_WEIGHT, params={}),
    }


def _phase1_split_head_events() -> dict[str, EventTermCfg]:
    """Randomisation and pushes; the base removed every non-reset event."""
    base = SceneEntityCfg("robot", body_names=("base",))
    return {
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS),
                "operation": "abs",
                "ranges": _FRICTION,
                "shared_random": True,  # one surface: all four wheels alike
            },
        ),
        "encoder_bias": EventTermCfg(
            func=dr.encoder_bias,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": _ENCODER_BIAS},
        ),
        "payload": EventTermCfg(
            func=xdr.payload_on_top,
            mode="reset",
            params={
                "asset_cfg": base,
                "mass_range": _PAYLOAD_MASS,
                "com_shift_x": _PAYLOAD_COM_SHIFT_XY,
                "com_shift_y": _PAYLOAD_COM_SHIFT_XY,
                "com_shift_z": _PAYLOAD_COM_SHIFT_Z,
                "pos_min": _PAYLOAD_POS_MIN,
                "pos_max": _PAYLOAD_POS_MAX,
                "robot_mass": _ROBOT_MASS,
                "robot_com": _ROBOT_COM,
                "half_size": _PAYLOAD_HALF_SIZE,
                "zero_frac": _PAYLOAD_ZERO_FRAC,
                "envelope": _PAYLOAD_ENVELOPE_START,
            },
        ),
        # The PS push as a force, so payload changes its effect. Starts at 0 N;
        # the push_ramp schedule scales it up to _PUSH_FORCE_N.
        "push_force": EventTermCfg(
            func=xdr.horizontal_push_impulse,
            mode="step",
            params={
                "asset_cfg": base,
                "force_magnitude": (0.0, 0.0),
                "duration_s": _PUSH_DURATION_S,
                "cooldown_s": _PUSH_COOLDOWN_S,
            },
        ),
        # After push_force in the dict, so it runs after it each step: the push
        # zeroes the whole base wrench when it expires, this rewrites the torque.
        "yaw_moment": EventTermCfg(
            func=xdr.constant_yaw_moment,
            mode="step",
            params={
                "asset_cfg": base,
                "torque_range": _YAW_MOMENT_NM,
                "zero_frac": _YAW_MOMENT_ZERO_FRAC,
            },
        ),
    }


def _wheel_lock_event(frictionloss: float | tuple[float, float]) -> EventTermCfg:
    """Hold the wheels with dry joint friction [N m], written at every reset
    (``wheel_lock_ramp`` moves the value)."""
    return EventTermCfg(
        func=dr.joint_friction,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            "operation": "abs",
            "ranges": frictionloss if isinstance(frictionloss, tuple) else (frictionloss, frictionloss),
            # One draw per env for its four wheels: an uneven lock pulls the robot in yaw.
            "shared_random": True,
        },
    )


def _wheel_motor_off_event() -> EventTermCfg:
    """Wheel velocity loop gain to 0 for the whole stage: with target 0 it
    added 0.5 N m s/rad on top of the lock, more than stage 2 can push with.
    Run-time only: the actuator cfg (and ``deploy.yaml``) keep kd 0.5."""
    return EventTermCfg(
        func=xdr.actuator_damping,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=WHEEL_JOINT_NAMES),
            "damping": _WHEEL_MOTOR_KD,
        },
    )


def dhav1w_phase1_split_head_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_base_split_head_env_cfg(play=play)

    # ================= wheels: soft lock, motor off (play in the end range) =================
    cfg.events["wheel_lock"] = _wheel_lock_event(_WHEEL_LOCK_PLAY if play else _WHEEL_LOCK_START)
    cfg.events["wheel_motor_off"] = _wheel_motor_off_event()

    # ================= rewards =================
    cfg.rewards["action_rate"].weight = _ACTION_RATE_WEIGHT[0]
    cfg.rewards["smoothness"].weight = _SMOOTHNESS_WEIGHT
    x_lin = cfg.rewards["track_lin_vel_x_lin"]
    x_lin.weight = _TRACK_X_LIN_WEIGHT
    x_lin.params = {**x_lin.params, "scale": _TRACK_X_LIN_SCALE}
    cfg.rewards["track_lin_vel_x"].weight = _TRACK_X_WEIGHT
    cfg.rewards["track_avg_lin_vel_xy"].weight = _TRACK_AVG_XY_WEIGHT
    cfg.rewards["track_lin_vel_y"].weight = _TRACK_Y_WEIGHT
    cfg.rewards["flat_orientation"].weight = _FLAT_ORIENTATION_WEIGHT
    cfg.rewards["ang_vel_xy"].weight = _ANG_VEL_XY_WEIGHT
    cfg.rewards["heading_hold"].weight = _HEADING_HOLD_WEIGHT[0]
    base_height = cfg.rewards["base_height"]
    base_height.params = {**base_height.params, "over_height_gain": _OVER_HEIGHT_GAIN}
    cfg.rewards.update(_phase1_split_head_rewards())

    # ================= commands: twist =================
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.ranges.lin_vel_y = (-_Y_MAX, _Y_MAX)
    twist.ranges.ang_vel_z = (-_WZ_MAX, _WZ_MAX)
    twist.max_turn_accel = _MAX_TURN_ACCEL
    twist.lateral_fade_speed = _LATERAL_FADE_SPEED
    twist.lateral_fade_min_frac = _LATERAL_FADE_MIN_FRAC

    if not play:
        # Ceilings, before with_speed_target: it sizes the obstacle columns
        # from terrain_speed_caps and keeps the other fractions.
        twist.terrain_speed_caps = {**twist.terrain_speed_caps, **_OBSTACLE_SPEED_CAPS}
        params = cfg.curriculum["speed_terrain_levels"].params
        params["column_fracs"] = {**params["column_fracs"], "uneven": _UNEVEN_FRAC}

    # Speed target: curriculum ceiling, x / averaged-xy kernels (k 0.3).
    with_speed_target(cfg, _TARGET, k=_TRACK_K)

    if play:
        # The trained envelope (the viser joystick sizes its sliders from it),
        # on the nominal robot (no randomisation events).
        twist.ranges.lin_vel_x = (-_X_REVERSE, _TARGET)
        return cfg

    twist.rel_standing_envs = _STANDING_ENVS
    twist.rel_atcap_envs = _ATCAP_ENVS
    twist.rel_axis_only_envs = _AXIS_ONLY_ENVS
    twist.axis_only_min_frac = _AXIS_ONLY_MIN_FRAC
    twist.rel_probe_envs = _PROBE_ENVS

    # ================= events: randomisation and pushes =================
    cfg.events.update(_phase1_split_head_events())

    # ================= curriculum =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["max_fall_frac_up"] = _MAX_FALL_FRAC_UP
    params["min_fall_frac_down"] = _MIN_FALL_FRAC_DOWN
    params["promote_err"] = _PROMOTE_ERR
    params["max_abs_err_up"] = None
    params["max_abs_err_down"] = None
    # Rows climb from the previous ceilings, so obstacle height climbs as before
    # while the cap may go higher (uneven: rows stayed at 0 until well past
    # iteration 1000 when they waited for the ceiling).
    params["row_promote_cap_by_column"] = dict(_ROW_PROMOTE_CAPS)
    cfg.curriculum["payload"] = CurriculumTermCfg(
        func=payload_envelope,
        params={
            "event_name": "payload",
            "start": _PAYLOAD_ENVELOPE_START,
            "ramp_steps": _PAYLOAD_RAMP_ITERS * _STEPS_PER_ITER,
            "hold_steps": _PAYLOAD_HOLD_ITERS * _STEPS_PER_ITER,
        },
    )
    cfg.curriculum["push_ramp"] = CurriculumTermCfg(
        func=event_range_ramp,
        params={
            "event_name": "push_force",
            "param_name": "force_magnitude",
            "full_range": _PUSH_FORCE_N,
            "start_step": _PUSH_RAMP_ITERS[0] * _STEPS_PER_ITER,
            "end_step": _PUSH_RAMP_ITERS[1] * _STEPS_PER_ITER,
        },
    )
    cfg.curriculum["wheel_lock_ramp"] = CurriculumTermCfg(
        func=event_range_ramp,
        params={
            "event_name": "wheel_lock",
            "param_name": "ranges",
            "start_range": (_WHEEL_LOCK_START, _WHEEL_LOCK_START),
            "full_range": _WHEEL_LOCK_END,
            "start_step": _WHEEL_LOCK_RAMP_ITERS[0] * _STEPS_PER_ITER,
            "end_step": _WHEEL_LOCK_RAMP_ITERS[1] * _STEPS_PER_ITER,
        },
    )
    for name, (w0, w1), (i0, i1) in (
        ("wheel_contact_slip", _CONTACT_SLIP_WEIGHT, _CONTACT_SLIP_RAMP_ITERS),
        ("heading_hold", _HEADING_HOLD_WEIGHT, _HEADING_HOLD_RAMP_ITERS),
        ("action_rate", _ACTION_RATE_WEIGHT, _ACTION_RATE_RAMP_ITERS),
        ("wheel_landing_impulse", _LANDING_IMPULSE_WEIGHT, _LANDING_RAMP_ITERS),
        ("wheel_landing_approach_slip", _LANDING_APPROACH_WEIGHT, _LANDING_RAMP_ITERS),
    ):
        cfg.curriculum[f"{name}_ramp"] = CurriculumTermCfg(
            func=reward_weight_ramp,
            params={
                "term_name": name,
                "start_weight": w0,
                "end_weight": w1,
                "start_step": i0 * _STEPS_PER_ITER,
                "end_step": i1 * _STEPS_PER_ITER,
            },
        )

    return cfg
