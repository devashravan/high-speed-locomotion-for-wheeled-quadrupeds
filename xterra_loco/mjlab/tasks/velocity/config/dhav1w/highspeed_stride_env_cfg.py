"""dhav1w ``highspeed_stride`` env: the trot ``highspeed_run`` env + a stroke gait
inside the motors' operating region, aimed at 5+ m/s.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride-Dhav1w-Phase3`` (from
scratch, speed cap from 0.5 m/s) and
``xTerra-Mjlab-Velocity-HighSpeedStrideWarm-Dhav1w-Phase3`` (for
``--warm_start`` from a ``highspeed_run`` checkpoint, speed cap from 3.0 m/s).
Builds on :func:`.highspeed_run_env_cfg.dhav1w_highspeed_run_trot_env_cfg`;
observations, actions, the network and the deploy contract are unchanged, so a
``highspeed_run`` checkpoint warm-starts as is.

Why run 2 of ``highspeed_run`` rolled (docs/doc.md section 8): rolling is a
strong local optimum, the trot reward pays 0 while all four wheels are down,
nothing paid for speed past the wheels, and the 0.35 m/s absolute exam froze the
cap at 3.8 while the robot rolled at ~3.4 m/s.

The physics that picks the gait (motor operating region, MOR). Every motor
follows ``tau_max(w) = sat (1 - |w| / w_nl)``: hip/thigh 40 N.m, w_nl 19.0 rad/s;
calf 80 N.m, w_nl 9.5 rad/s; wheel 14 N.m, w_nl 45 rad/s (a grounded wheel above
45 rad/s, i.e. 3.87 m/s, can only brake). The axle moves 0.354 m per rad of
thigh. Running purely on the legs at 5 m/s sweeps the stance foot back at
5 m/s, a thigh speed of ~14 rad/s, where the motor has ~25 % of its torque left
(the calf, half as fast, is worse). A STROKE gait keeps the wheels rolling just
under their limit (~40 rad/s = 3.4 m/s) and lets the stance legs sweep their
wheels backwards under the body: for a non-slipping wheel ``v_body = omega R +
s``, so 5 m/s needs a stroke of only ~1.6 m/s (thigh ~4.5 rad/s, ~76 % of its
torque) and the swing pair returns through the air. Like a speed skater with
wheels: the legs add speed on top of the wheels instead of replacing them.

Changes on top of ``highspeed_run`` (trot):

S1. ``stance_stroke`` (+1.0 x g): signed stroke speed of the grounded wheels
    (trunk minus axle forward speed); back on the ground pays, forward on the
    ground costs, so only "push on the ground, return through the air" pays.
S2. ``beyond_roll_speed`` (+1.5, Manit Phase 5): the share of the command above
    3.2 m/s that the trunk actually reaches.
S3. ``stance_leg_power`` (+0.5 x g): net mechanical power of the grounded legs,
    only while the trunk is slower than commanded ("use the torque").
H1. Hound MOR: ``motor_operating_region`` (-0.5, always on): PD torque demands
    outside each leg motor's torque-speed region. With it, the box-torque and
    torque-rate costs fade out at speed (``joint_torques`` x(1 - g),
    ``joint_torque_rate`` x(1 - 0.9g)): torque and power up to the edge of the
    MOR are free.
R1. More stride freedom at speed: ``action_rate`` / ``smoothness`` x(1 - 0.8g)
    (was 0.5), ``ground_reaction_force_moving`` x(1 - 0.8g), ``soft_landing``
    x(1 - 0.5g) (``landing_descent`` already prices hard landings).
R2. ``swing_height`` target 8 -> 5 cm: a stroke return on flat ground needs
    clearance, not a high step, and a 3 Hz stride has no time for 8 cm.
C1. Speed exam relative-only above a 3.4 m/s cap (Manit Phase 5), optional
    starting cap (``x_start``).
C2. Dash lane 4.5-7.0 -> 4.0-6.5 m/s: the frontier the stroke can reach.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_tracking_stride

from .env_cfgs import AXLE_SITES
from .highspeed_run_env_cfg import (
    _SPEED_V0,
    _SPEED_V1,
    _speed_scale,
    dhav1w_highspeed_run_trot_env_cfg,
)
from .new_env_cfg import _LEGS

_X_START_WARM = 3.0          # C1: starting speed cap for warm starts [m/s]
_ROLL_LIMIT = 3.4            # C1: exam is relative-only above this cap [m/s]
_DASH_RANGE = (4.0, 6.5)     # C2
_STROKE_WEIGHT = 1.0         # S1
_STROKE_MAX = 2.0            # S1: per-wheel stroke clip [m/s]
_BEYOND_ROLL_WEIGHT = 1.5    # S2
_BEYOND_ROLL_V = 3.2         # S2
_POWER_WEIGHT = 0.5          # S3
_POWER_REF = 200.0           # S3 [W]
_MOR_WEIGHT = -0.5           # H1
_SWING_HEIGHT = 0.05         # R2 [m]
_LEG_JOINTS = tuple(f"{leg}_{j}_joint" for leg in _LEGS for j in ("hip", "thigh", "calf"))


def _highspeed_stride_env_cfg(play: bool, x_start: float | None) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_run_trot_env_cfg(play=play)
    R = cfg.rewards
    contact = {"sensor_name": "wheels_ground_contact", "command_name": "twist"}
    gate = {"v0": _SPEED_V0, "v1": _SPEED_V1}
    legs = SceneEntityCfg("robot", joint_names=_LEG_JOINTS, preserve_order=True)

    # ================= S1: stroke =================
    R["stance_stroke"] = RewardTermCfg(
        func=xr.stance_stroke, weight=_STROKE_WEIGHT,
        params={**contact, **gate, "s_max": _STROKE_MAX,
                "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES,
                                            preserve_order=True)},
    )

    # ================= S2: speed past the wheels =================
    R["beyond_roll_speed"] = RewardTermCfg(
        func=xr.beyond_roll_speed, weight=_BEYOND_ROLL_WEIGHT,
        params={"command_name": "twist", "v_roll": _BEYOND_ROLL_V, "ramp": 0.4},
    )

    # ================= S3: stance-leg power while too slow =================
    R["stance_leg_power"] = RewardTermCfg(
        func=xr.stance_leg_power, weight=_POWER_WEIGHT,
        params={**contact, **gate, "asset_cfg": legs, "p_ref": _POWER_REF},
    )

    # ================= H1: Hound motor operating region =================
    R["motor_operating_region"] = RewardTermCfg(
        func=xr.motor_operating_region, weight=_MOR_WEIGHT, params={"asset_cfg": legs},
    )
    _speed_scale(R, "joint_torques", 1.0)
    _speed_scale(R, "joint_torque_rate", 0.9)

    # ================= R1: stride freedom at speed =================
    for name in ("action_rate", "smoothness"):
        assert R[name].params.get("_inner"), f"{name} should already be speed-scaled"
        R[name].params = {**R[name].params, "_relax": 0.8}
    _speed_scale(R, "ground_reaction_force_moving", 0.8)
    _speed_scale(R, "soft_landing", 0.5)

    # ================= R2: lower swing clearance =================
    R["swing_height"].params = {**R["swing_height"].params, "target_height": _SWING_HEIGHT}

    # ================= C1, C2: curriculum and dash lane =================
    if not play:
        speed = cfg.curriculum["speed_levels"]
        speed.func = speed_from_tracking_stride
        speed.params = {**speed.params, "x_start": x_start,
                        "abs_err_free_above": _ROLL_LIMIT}
        cfg.commands["twist"].dash_range = _DASH_RANGE

    return cfg


def dhav1w_highspeed_stride_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Trot ``highspeed_run`` + stroke gait in the MOR, speed cap from 0.5 m/s."""
    return _highspeed_stride_env_cfg(play, x_start=None)


def dhav1w_highspeed_stride_warm_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """As :func:`dhav1w_highspeed_stride_env_cfg`, speed cap from 3.0 m/s (warm start)."""
    return _highspeed_stride_env_cfg(play, x_start=_X_START_WARM)
