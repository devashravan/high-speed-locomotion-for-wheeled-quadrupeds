"""dhav1w ``highspeed_stride3`` env: ``highspeed_stride2`` + robustness at ~5 m/s.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3-Dhav1w-Phase3`` (with
the staged mirror symmetry, ``highspeed_stride3_rl_cfg.py``) and
``...-HighSpeedStride3NoMirror-...`` (the same env without it, the ablation).
For ``--warm_start`` from a ``highspeed_stride2`` checkpoint: observations,
actions, network and the deploy contract are unchanged. Builds on
:func:`.highspeed_stride2_env_cfg.dhav1w_highspeed_stride2_env_cfg`.

Why (Phase 0, docs/doc.md section 11; stride2 model_3500 in MuJoCo): it cruises
5.18 m/s with a -7.1 deg roll lean (right hips splayed ~0.4 rad, left ~0.1),
dashes never turn (``vy = wz = 0``) and only run on the flat column, forward
tracking is boosted x(1+g) at speed while yaw tracking is not, the running
pushes are half size, touchdowns skid 0.36-0.47 m/s (p90 1.1 m/s rear) at
first contact, the calves run above 80 % of their no-load speed 25 % of the
time, 43 % of the time no wheel is down, and the launch takes 12 m to reach
5 m/s.

Y1. Yaw at speed, inside the physics. The twist term becomes
    ``XTerraStrideVelocityCommand``: the yaw rewards track the command clipped
    to ``|vx * wz| <= 2.5 m/s^2`` (``yaw_target``; ~0.5 rad/s at 5 m/s); dash
    segments are 30 % straight, 50 % turning inside the envelope, 20 % beyond
    it (up to 1 rad/s, target clipped); 25 % of dash episodes hold a heading
    (+-30 deg target); dashes also run on ``random_rough`` (4.0-5.5 m/s).
    Yaw tracking is boosted x(1+g) like forward tracking.
Y2. ``roll_lowpass`` (-25): squared 0.5 s EMA of gravity_y, never relaxed. The
    left/right mirror itself is in the runner cfg (staged symmetry PPO).
Y3. ``touchdown_rim_match`` (-1.5 x g): rim vs axle forward speed at each
    first contact (swing-leg retraction).
Y4. ``stance_stroke`` clip 2 -> 3 m/s, weight x1.5 (same pay per m/s of
    stroke below 2 m/s); ``calf_speed_reserve`` (-1.0 x g, u0 0.8 of the
    motor no-load speed); swing clearance 5 -> 3 cm.
Y5. Speed exam on representative robots (wheel friction >= 0.5, payload
    <= 10 kg; ``speed_from_tracking_stride3``), fall bars back to 10 % raise
    / 20 % lower above 3.4 m/s, ceiling 7 -> 6 m/s, start cap 5.0 m/s.
Y6. Running pushes: the stride2 half-size relaxation walks back to full size
    (``ramped_speed_push_impulse``) over ~30k env steps while at-cap falls stay
    < 10 %.
Y7. ``tilt_margin`` (-10): roll or pitch beyond 25 deg (hardware cutoff 70).
Y8. Launch: at-rest starts ramp over 0.5 s (the evaluator's throttle ramp,
    was 1.0 s); ``launch_accel`` (+1.0) pays forward acceleration in the first
    6 s of an at-rest dash while below 90 % of the command.
Y9. Hardware margins (both fail the proxy's hardware audit today):
    ``calf_end_stop`` (-10): calves kept 0.05 rad off their hard extension
    stop (RL calf is 0.07 rad into it 12 % of the time at 5 m/s);
    ``hip_tuck`` (-20): inward hip angle beyond 0.2 rad (the right legs tuck
    0.3-0.5 rad; in two Monte-Carlo worlds the FR thigh hit the trunk);
    ``self_collision`` -1 -> -3.
Dash lane 4.5-7.0 -> 4.5-6.5 m/s (the gait saturates at ~5.25).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraRunVelocityCommandCfg,
    XTerraStrideVelocityCommandCfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import speed_from_tracking_stride3

from .env_cfgs import AXLE_SITES
from .highspeed_run_env_cfg import _SPEED_V0, _SPEED_V1, _speed_scale
from .highspeed_stride2_env_cfg import dhav1w_highspeed_stride2_env_cfg
from .new_env_cfg import _LEGS

# Y1
_LAT_ACC_MAX = 2.5             # [m/s^2]
_DASH_WZ_MAX = 1.0             # [rad/s]
_DASH_TERRAINS = ("flat", "random_rough")
_DASH_TERRAIN_RANGES = {"random_rough": (4.0, 5.5)}
_DASH_RANGE = (4.5, 6.5)
_YAW_BOOST = 1.0
# Y2
_ROLL_LOWPASS_WEIGHT = -25.0
_ROLL_TAU_S = 0.5
# Y3
_TOUCHDOWN_WEIGHT = -1.5
# Y4
_STROKE_MAX = 3.0
_STROKE_WEIGHT = 1.5 * 1.5     # stride2's 1.5, x1.5 for the wider clip
_CALF_RESERVE_WEIGHT = -1.0
_CALF_RESERVE_U0 = 0.8
_SWING_HEIGHT = 0.03
# Y5
_X_START = 5.0
_X_MAX = 6.0
_FALL_UP_ABOVE = 0.10
_FALL_DOWN_ABOVE = 0.20
_EXAM_MIN_FRICTION = 0.5
_EXAM_MAX_PAYLOAD_KG = 10.0
# Y6
_PUSH_RELAX_START = 0.5
_PUSH_RAMP_STEPS = 30_000
_PUSH_MAX_FALL_FRAC = 0.10
# Y7
_TILT_WEIGHT = -10.0
_TILT_LIMIT_DEG = 25.0
# Y8
_START_RAMP_S = 0.5
_LAUNCH_WINDOW_S = 6.0
_LAUNCH_WEIGHT = 1.0
# Y9
_CALF_STOP_WEIGHT = -10.0
_CALF_STOP_MARGIN = 0.05
_HIP_TUCK_WEIGHT = -20.0
_HIP_TUCK_LIMIT = 0.2
_SELF_COLLISION_WEIGHT = -3.0

_WHEEL_JOINTS = tuple(f"{leg}_wheel_joint" for leg in _LEGS)
_CALF_JOINTS = tuple(f"{leg}_calf_joint" for leg in _LEGS)
_HIP_JOINTS = tuple(f"{leg}_hip_joint" for leg in _LEGS)


def _upgrade_twist(cfg: ManagerBasedRlEnvCfg) -> XTerraStrideVelocityCommandCfg:
    old = cfg.commands["twist"]
    assert isinstance(old, XTerraRunVelocityCommandCfg), type(old)
    twist = XTerraStrideVelocityCommandCfg(
        **{k: getattr(old, k) for k in old.__dataclass_fields__}
    )
    cfg.commands["twist"] = twist
    return twist


def _highspeed_stride3_env_cfg(play: bool) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride2_env_cfg(play=play)
    R = cfg.rewards
    contact = {"sensor_name": "wheels_ground_contact", "command_name": "twist"}
    gate = {"v0": _SPEED_V0, "v1": _SPEED_V1}
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)

    # ================= Y1: yaw at speed =================
    twist = _upgrade_twist(cfg)
    twist.lat_acc_max = _LAT_ACC_MAX
    twist.dash_wz_max = _DASH_WZ_MAX
    assert R["track_ang_vel_z"].func is xr.track_ang_vel_z_percmd_exp
    assert R["track_ang_vel_z_lin"].func is xr.track_ang_vel_z_lin
    R["track_ang_vel_z"].func = xr.track_ang_vel_z_percmd_safe_exp
    R["track_ang_vel_z_lin"].func = xr.track_ang_vel_z_safe_lin
    for name in ("track_ang_vel_z", "track_ang_vel_z_lin"):
        _speed_scale(R, name, -_YAW_BOOST)

    # ================= Y2: constant lean =================
    R["roll_lowpass"] = RewardTermCfg(
        func=xr.roll_lowpass, weight=_ROLL_LOWPASS_WEIGHT, params={"tau_s": _ROLL_TAU_S},
    )

    # ================= Y3: touchdown rim speed =================
    R["touchdown_rim_match"] = RewardTermCfg(
        func=xr.touchdown_rim_match, weight=_TOUCHDOWN_WEIGHT,
        params={**contact, **gate, "asset_cfg": axles,
                "wheel_cfg": SceneEntityCfg("robot", joint_names=_WHEEL_JOINTS, preserve_order=True)},
    )

    # ================= Y4: stroke clip, calf reserve, swing =================
    R["stance_stroke"].weight = _STROKE_WEIGHT
    R["stance_stroke"].params = {**R["stance_stroke"].params, "s_max": _STROKE_MAX}
    reserve = xr.motor_speed_reserve
    R["calf_speed_reserve"] = RewardTermCfg(
        func=xr.speed_gated, weight=_CALF_RESERVE_WEIGHT,
        params={"_inner": f"{reserve.__module__}.{reserve.__qualname__}", "_cmd": "twist",
                "_v0": _SPEED_V0, "_v1": _SPEED_V1, "u0": _CALF_RESERVE_U0, "max_excess": 1.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=_CALF_JOINTS, preserve_order=True)},
    )
    R["swing_height"].params = {**R["swing_height"].params, "target_height": _SWING_HEIGHT}

    # ================= Y7: tilt margin =================
    R["tilt_margin"] = RewardTermCfg(
        func=xr.tilt_margin, weight=_TILT_WEIGHT, params={"limit_deg": _TILT_LIMIT_DEG},
    )

    # ================= Y8: launch =================
    R["launch_accel"] = RewardTermCfg(
        func=xr.launch_accel, weight=_LAUNCH_WEIGHT, params={"command_name": "twist"},
    )

    # ================= Y9: hardware margins =================
    R["calf_end_stop"] = RewardTermCfg(
        func=xr.joint_end_stop, weight=_CALF_STOP_WEIGHT,
        params={"margin": _CALF_STOP_MARGIN,
                "asset_cfg": SceneEntityCfg("robot", joint_names=_CALF_JOINTS, preserve_order=True)},
    )
    R["hip_tuck"] = RewardTermCfg(
        func=xr.hip_tuck, weight=_HIP_TUCK_WEIGHT,
        params={"limit": _HIP_TUCK_LIMIT,
                "asset_cfg": SceneEntityCfg("robot", joint_names=_HIP_JOINTS, preserve_order=True)},
    )
    R["self_collision"].weight = _SELF_COLLISION_WEIGHT

    if play:
        return cfg

    # ================= Y1 (training): dash lanes =================
    twist.dash_range = _DASH_RANGE
    twist.dash_terrains = _DASH_TERRAINS
    twist.dash_terrain_ranges = dict(_DASH_TERRAIN_RANGES)
    twist.start_ramp_s = _START_RAMP_S
    twist.launch_window_s = _LAUNCH_WINDOW_S

    # ================= Y5: speed exam =================
    speed = cfg.curriculum["speed_levels"]
    speed.func = speed_from_tracking_stride3
    speed.params = {
        **speed.params,
        "x_max": _X_MAX,
        "x_start": _X_START,
        "max_fall_frac_up_above": _FALL_UP_ABOVE,
        "min_fall_frac_down_above": _FALL_DOWN_ABOVE,
        "exam_min_friction": _EXAM_MIN_FRICTION,
        "exam_max_payload_kg": _EXAM_MAX_PAYLOAD_KG,
    }

    # ================= Y6: running pushes back to full size =================
    push = cfg.events["push_force"]
    assert push.func is xdr.speed_scaled_push_impulse, push.func
    push.func = xdr.ramped_speed_push_impulse
    push.params = {**push.params, "push_relax_start": _PUSH_RELAX_START,
                   "ramp_steps": _PUSH_RAMP_STEPS, "max_fall_frac": _PUSH_MAX_FALL_FRAC}

    return cfg


def dhav1w_highspeed_stride3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride2`` + yaw at speed, lean, touchdown, exam, pushes, tilt, launch."""
    return _highspeed_stride3_env_cfg(play)
