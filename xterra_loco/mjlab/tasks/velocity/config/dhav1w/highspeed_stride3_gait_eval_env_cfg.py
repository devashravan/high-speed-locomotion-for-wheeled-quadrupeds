"""dhav1w ``highspeed_stride3_gait_eval`` env: ``highspeed_stride3_gait`` on the
evaluator's wheel contact, with hard hardware limits and more pay for speed and
yaw at speed.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitEval-Dhav1w-Phase3``
(mirror-equivariant actor, CaT PPO; ``highspeed_stride3_gait_eval_rl_cfg.py``).
Same actor and critic observations, actions, network and deploy contract as the
gait-mirror task, so gait mirror ``model_1999`` warm-starts as is (the extra
``cat`` observation group feeds neither network). Builds on
:func:`.highspeed_stride3_gait_env_cfg.dhav1w_highspeed_stride3_gait_env_cfg`.
Plan and reasoning: project doc ``claude/next-run-plan.md``.

Why. xTerra's evaluator scores with condim-6 wheels (rolling resistance 0.01 m);
training used condim 3 (none). In the flying trot a stance wheel carries
~225 N, so it loses 2.25 N.m to rolling resistance: at the 38 rad/s the gait
uses, the wheel's net torque is 14(1 - w/45) - 0.2 - 0.0339 w - 2.25 = -1.56 N.m,
an 18 N brake. On the evaluator a stance wheel only pushes below ~34 rad/s, so
5.3 m/s needs a ~2.4 m/s stance stroke (v = wR + v_ret). A policy trained
without the drag never had a reason to learn that; this task trains on the
scored physics. Gait mirror model_1999: 4.88 m/s top, 23/23 in the proxy,
calf 0.053 rad past its stop, yaw at 5 m/s 45-49 % tracked.

E1. Evaluator contact (``EVAL_COLLISION``): wheels condim 6, friction
    0.8 / 0.02 / 0.01, solimp width 0.001; body geoms condim 3; self-collision
    kept (conaffinity 1). Play mode too, so mjlab play matches the evaluator.
E2. Ground per episode (``wheel_contact_softness``): rolling friction
    U(0.005, 0.015) m around the evaluator's 0.01; contact time constant
    U(0.02, 0.03) s (grass / turf). Sliding friction stays with
    ``foot_friction``.
E3. Motor strength (``motor_strength_scale``): stall torque and cap x U(0.9, 1.1)
    per joint per episode (the proxy's Monte-Carlo worlds; real motors).
C1. Constraints as Terminations (``cat`` group, ``rl/cat_ppo.py``), p_max 0.05:
    calf within 0.02 rad of its extension stop (full at the stop), hip tuck past
    0.25 rad, tilt past 35 deg, motor operating region, calf above 90 % of
    no-load speed. The matching penalties stay.
S1. Forward tracking at speed: x(1 + g) -> x(1 + 1.5 g) (HOUND: raise tracking,
    don't relax the penalties).
S2. Sharper forward tracking at speed: ``track_lin_vel_x`` std cap 2.8 -> 1.2 m/s,
    ``track_avg_lin_vel_xy`` 1.89 -> 0.8 (std = 0.4 |cmd| below the cap, so
    nothing changes up to 3 m/s). At a 5 m/s command, 1 m/s short cost 22 % of
    the term with std 2.0; with 1.2 it costs 50 % (Manit P5/P6: a wide kernel
    lets the policy settle ~1 m/s short).
S3. Speed curriculum on true speed: start cap 5.0 -> 4.6 m/s, ceiling 6.0 -> 6.5.
Y1. Yaw at speed: lateral-acceleration envelope 2.5 -> 3.0 m/s^2 (tip limit
    ~g * 0.145 / 0.354 = 4 m/s^2; the gait uses ~1.2); yaw tracking
    x(1 + g) -> x(1 + 1.5 g).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_stride3_gait_env_cfg import dhav1w_highspeed_stride3_gait_env_cfg
from .new_env_cfg import _LEGS

CAT_GROUP = "cat"
_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in _LEGS)
# E2, E3
_ROLLING_RANGE = (0.005, 0.015)    # [m]
_TIMECONST_RANGE = (0.02, 0.03)    # [s]
_MOTOR_SCALE_RANGE = (0.9, 1.1)
# C1
_CAT_P_MAX = 0.05
_CAT_CALF_STOP_MARGIN = 0.02       # [rad]
_CAT_HIP_TUCK_LIMIT = 0.25         # [rad]
_CAT_TILT_DEG = 35.0
# S1, Y1
_TRACK_BOOST = 1.5                 # x(1 + boost * g); stride3 / gait: 1.0
_YAW_BOOST = 1.5
_LAT_ACC_MAX = 3.0                 # [m/s^2]
# S2
_TRACK_X_STD_MAX = 1.2             # [m/s]
_TRACK_AVG_STD_MAX = 0.8           # [m/s]
# S3
_X_START = 4.6
_X_MAX = 6.5


def _set_boost(R: dict, name: str, boost: float) -> None:
    t = R[name]
    assert t.func is xr.speed_relaxed and t.params["_relax"] == -1.0, (name, t.params.get("_relax"))
    t.params = {**t.params, "_relax": -boost}


def dhav1w_highspeed_stride3_gait_eval_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride3_gait`` + evaluator wheel contact, ground / motor DR,
    CaT group, sharper and larger tracking at speed, wider yaw envelope."""
    cfg = dhav1w_highspeed_stride3_gait_env_cfg(play=play)
    R = cfg.rewards

    # ================= E1: evaluator contact =================
    robot = cfg.scene.entities["robot"]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, collisions=(EVAL_COLLISION,))

    # ================= C1: CaT termination probability =================
    cfg.observations[CAT_GROUP] = ObservationGroupCfg(
        terms={"cat_delta": ObservationTermCfg(
            func=xo.cat_constraint_delta,
            params={"p_max": _CAT_P_MAX, "calf_stop_margin": _CAT_CALF_STOP_MARGIN,
                    "hip_tuck_limit": _CAT_HIP_TUCK_LIMIT, "tilt_deg": _CAT_TILT_DEG},
        )},
        concatenate_terms=True,
        enable_corruption=False,
    )

    # ================= S1, S2: forward tracking at speed =================
    for name in ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy"):
        _set_boost(R, name, _TRACK_BOOST)
    for name, std_max in (("track_lin_vel_x", _TRACK_X_STD_MAX),
                          ("track_avg_lin_vel_xy", _TRACK_AVG_STD_MAX)):
        assert "std_max" in R[name].params, (name, R[name].params)
        R[name].params = {**R[name].params, "std_max": std_max}

    # ================= Y1: yaw at speed =================
    cfg.commands["twist"].lat_acc_max = _LAT_ACC_MAX
    for name in ("track_ang_vel_z", "track_ang_vel_z_lin"):
        _set_boost(R, name, _YAW_BOOST)

    if play:
        return cfg

    # ================= E2, E3: ground and motor randomisation =================
    cfg.events["wheel_contact_softness"] = EventTermCfg(
        func=xdr.wheel_contact_softness, mode="reset",
        params={"timeconst_range": _TIMECONST_RANGE, "rolling_range": _ROLLING_RANGE,
                "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS)},
    )
    cfg.events["motor_strength"] = EventTermCfg(
        func=xdr.motor_strength_scale, mode="reset",
        params={"scale_range": _MOTOR_SCALE_RANGE, "asset_cfg": SceneEntityCfg("robot")},
    )

    # ================= S3: speed curriculum on true speed =================
    speed = cfg.curriculum["speed_levels"]
    assert "x_start" in speed.params and "x_max" in speed.params, speed.params
    speed.params = {**speed.params, "x_start": _X_START, "x_max": _X_MAX}
    assert R["directional_progress"].params["max_progress_rate"] >= _X_MAX

    return cfg
