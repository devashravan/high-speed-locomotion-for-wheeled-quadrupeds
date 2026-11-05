"""dhav1w ``highspeed_run`` env: ``new`` env + Stage 5 (speed) + the Hound recipe.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedRunTrot-Dhav1w-Phase3`` and
``xTerra-Mjlab-Velocity-HighSpeedRunBound-Dhav1w-Phase3``. Builds on
:func:`.new_env_cfg.dhav1w_new_env_cfg` (soumil_old's Phase2 + Phase3 stages
1-4). Observations, actions and the network are unchanged, so the deploy
contract is the Phase1 one. Meant to be trained FROM SCRATCH: warm starts from
rolling policies stay in the rolling optimum (~3.3-3.7 m/s), and the wheels
cannot carry the robot past ~3.9 m/s (a grounded wheel above 45 rad/s can only
brake), so the legs have to run.

Estimator label
  ``estimator_target`` group (true body velocity, training only), as in
  ``velocity_estimator_env_cfg.py``: the runner cfg uses the velocity-estimator
  actor.

Stage 5 (soumil_old ``phase3_env_cfg.py`` at ``XT_STAGE=5``, ported unchanged
except the ceiling): speed gate g = clip((|vx_cmd| - 3.2) / 1.0, 0, 1);
joint_pos_penalty x(1 - 0.9g); wheel_air_dwell and wheel_contact_cycles off at
g = 1; lin_vel_z x(1 - 0.9g), ang_vel_xy x(1 - 0.8g), flat_orientation /
base_height / action_rate / smoothness x(1 - 0.5g), energy bonus off at g = 1;
``bound_gait`` (+0.5 * g); ``wheel_overspeed`` (-0.005 per rad/s over 44).

Hound recipe on top (Shin et al., "Reinforcement Learning for High-Speed
Quadrupedal Locomotion With Motor Operating Region Constraints", 6.5 m/s):

A2. Restart at speed: 25 % of timed-out episodes restart from the state they
    ended in (moved to the new spawn), first command within +-2 m/s of the
    forward speed (``record_continue_state`` / ``continue_from_recorded_state``
    events + the twist term's continue clamp).
A3. Every other episode start ramps the xy command from 0 over 1 s.
A4. Speed ceiling 7 m/s (Stage 5: 6; tracking std caps and the progress cap
    scale with it), plus DASH episodes: once the speed cap has reached
    2.5 m/s, 35 % of the flat-column episodes are dash episodes (every segment a
    straight vx ~ U(4.5, 7) command whatever the cap is). They never enter the
    speed exam, so the tracking curriculum is not the only way to meet running
    speeds and dash falls cannot hold the cap back.
A5. Forward tracking weighted x(1 + g): the stride penalties fade with g, the
    tracking pay grows with it.
A6. Gait guidance at speed: TROT (``trot_gait`` +1.0 * g, replaces
    ``bound_gait``) or BOUND (``bound_gait`` 0.5 -> 1.0 * g).
B1. Landing speed: ``foot_descent_penalty`` (downward axle speed at each
    touchdown) x g, weight -2.
B2. Swing clearance: ``wheel_swing_height`` (peak wheel clearance per swing vs
    8 cm, at touchdown) x g, weight -1.
C2. More flat ground: flat 0.20 -> 0.40, random_rough 0.20 -> 0.15, obstacles
    0.20 -> 0.15, stairs 0.20 -> 0.10 (slopes unchanged at 0.10 each).

C1 (exploration) and the trot variant's mirror switch are in
``highspeed_run_rl_cfg.py``.
"""

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gpr
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraRunVelocityCommandCfg,
    XTerraVelocityCommandCfg,
)

from .env_cfgs import AXLE_SITES
from .new_env_cfg import _LEGS, _X_REVERSE, dhav1w_new_env_cfg

_SPEED_V0 = 3.2                # Stage 5: speed gate 0 at this commanded |vx| ...
_SPEED_V1 = 4.2                # ... and 1 from here on (the wheels roll out at 3.44)
_X_MAX_RUN = 7.0               # A4: speed-curriculum ceiling (Stage 5: 6.0)
_DASH_RANGE = (4.5, 7.0)       # A4: dash lane forward command [m/s]
_REL_DASH_ENVS = 0.35          # A4: share of flat-column episodes that dash
_DASH_MIN_CAP = 2.5            # A4: no dashes until the speed cap reaches this
_CONTINUE_PROB = 0.25          # A2: share of time-outs restarted at speed
_CONTINUE_MAX_JUMP = 2.0       # A2: first command within +-this of the speed
_START_RAMP_S = 1.0            # A3: at-rest command ramp
_TRACK_BOOST = 1.0             # A5: tracking weight x(1 + boost * g)
_GAIT_WEIGHT = 1.0             # A6
_TERRAIN_PROPORTIONS = {       # C2 (sums to 1.0)
    "flat": 0.40,
    "random_rough": 0.15,
    "hf_pyramid_slope": 0.10,
    "hf_pyramid_slope_inv": 0.10,
    "obstacles": 0.15,
    "stairs": 0.10,
}


def _speed_scale(R: dict, name: str, relax: float) -> None:
    """Wrap ``R[name]`` in :func:`xr.speed_relaxed`: its value is scaled by
    ``1 - relax * g`` (``relax > 0`` fades it with speed, ``relax < 0`` grows
    it). Params stay at the top level (the manager resolves SceneEntityCfg
    values there)."""
    t = R[name]
    assert "_inner" not in t.params, f"{name} is already speed-scaled"
    t.params = {
        "_inner": f"{t.func.__module__}.{t.func.__qualname__}",
        "_cmd": "twist", "_v0": _SPEED_V0, "_v1": _SPEED_V1, "_relax": relax,
        **t.params,
    }
    t.func = xr.speed_relaxed


def _highspeed_run_env_cfg(play: bool, gait: str) -> ManagerBasedRlEnvCfg:
    assert gait in ("trot", "bound"), gait
    cfg = dhav1w_new_env_cfg(play=play)
    R = cfg.rewards
    contact = {"sensor_name": "wheels_ground_contact", "command_name": "twist"}
    gate = {"v0": _SPEED_V0, "v1": _SPEED_V1}

    # ================= estimator label (training only) =================
    cfg.observations["estimator_target"] = ObservationGroupCfg(
        terms={
            "base_lin_vel": ObservationTermCfg(
                func=envs_mdp.builtin_sensor,
                params={"sensor_name": "robot/imu_lin_vel"},
                clip=(-100.0, 100.0),
            ),
        },
        concatenate_terms=True,
        enable_corruption=False,
    )

    # ================= Stage 5: speed (ceiling raised to 7, A4) =================
    for term, std_max in (("track_lin_vel_x", 0.4 * _X_MAX_RUN),
                          ("track_avg_lin_vel_xy", 0.27 * _X_MAX_RUN)):
        R[term].params = {**R[term].params, "std_max": std_max}
    R["directional_progress"].params = {
        **R["directional_progress"].params, "max_progress_rate": _X_MAX_RUN,
    }
    # What charged a stride fades with the commanded speed.
    relax_gate = {"speed_v0": _SPEED_V0, "speed_v1": _SPEED_V1}
    R["joint_pos_penalty"].params = {
        **R["joint_pos_penalty"].params, "speed_relax": 0.9, **relax_gate,
    }
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        R[name].params = {
            **R[name].params, "command_name": "twist", "speed_relax": 1.0, **relax_gate,
        }
    for name, relax in (("lin_vel_z", 0.9), ("ang_vel_xy", 0.8),
                        ("flat_orientation", 0.5), ("base_height", 0.5),
                        ("action_rate", 0.5), ("smoothness", 0.5),
                        ("energy_eff", 1.0)):
        _speed_scale(R, name, relax)
    R["bound_gait"] = RewardTermCfg(func=xr.bound_gait, weight=0.5, params={**contact, **gate})
    R["wheel_overspeed"] = RewardTermCfg(
        func=xr.wheel_overspeed, weight=-0.005,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=tuple(f"{leg}_wheel_joint" for leg in _LEGS),
                preserve_order=True,
            ),
            "limit": 44.0,
        },
    )

    # ================= twist: run command term (A2, A3, A4) =================
    old = cfg.commands["twist"]
    assert isinstance(old, XTerraVelocityCommandCfg)
    twist = XTerraRunVelocityCommandCfg(
        **{k: getattr(old, k) for k in old.__dataclass_fields__}
    )
    cfg.commands["twist"] = twist
    if play:
        if not os.environ.get("XT_PLAY_CMD", "").strip():  # keep a pinned command
            twist.ranges.lin_vel_x = (-_X_REVERSE, _X_MAX_RUN)
    else:
        cfg.curriculum["speed_levels"].params = {
            **cfg.curriculum["speed_levels"].params, "x_max": _X_MAX_RUN,
        }
        twist.rel_dash_envs = _REL_DASH_ENVS
        twist.dash_range = _DASH_RANGE
        twist.dash_terrains = ("flat",)
        twist.dash_min_cap = _DASH_MIN_CAP
        twist.continue_max_jump = _CONTINUE_MAX_JUMP
        twist.start_ramp_s = _START_RAMP_S
        assert twist.band_settle_s >= _START_RAMP_S, "the ramp would enter the speed exam"

        # A2: restart a share of time-outs at speed (runs after reset_base).
        cfg.events["record_continue_state"] = EventTermCfg(
            func=xdr.record_continue_state, mode="step",
            params={"asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES,
                                                preserve_order=True)},
        )
        cfg.events["continue_from_recorded_state"] = EventTermCfg(
            func=xdr.continue_from_recorded_state, mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "prob": _CONTINUE_PROB,
                "xy_range": cfg.events["reset_base"].params["pose_range"]["x"],
            },
        )

    # ================= A5: forward tracking pays more at speed =================
    for name in ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy"):
        _speed_scale(R, name, -_TRACK_BOOST)

    # ================= A6: gait guidance at speed =================
    if gait == "trot":
        R.pop("bound_gait")
        R["trot_gait"] = RewardTermCfg(
            func=xr.trot_gait, weight=_GAIT_WEIGHT, params={**contact, **gate},
        )
    else:
        R["bound_gait"].weight = _GAIT_WEIGHT

    # ================= B1: soft landings at speed =================
    descent = gpr.foot_descent_penalty
    R["landing_descent"] = RewardTermCfg(
        func=xr.speed_gated, weight=-2.0,
        params={
            "_inner": f"{descent.__module__}.{descent.__qualname__}",
            "_cmd": "twist", "_v0": _SPEED_V0, "_v1": _SPEED_V1,
            "asset_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
            "contact_sensor_name": "wheels_ground_contact",
            "d_max": 1.5,
        },
    )

    # ================= B2: swing clearance at speed =================
    R["swing_height"] = RewardTermCfg(
        func=xr.wheel_swing_height, weight=-1.0,
        params={**contact, **gate, "height_sensor_name": "foot_terrain_patch",
                "target_height": 0.08},
    )

    # ================= C2: more flat ground =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        assert set(gen.sub_terrains) == set(_TERRAIN_PROPORTIONS), sorted(gen.sub_terrains)
        for name, p in _TERRAIN_PROPORTIONS.items():
            gen.sub_terrains[name].proportion = p

    return cfg


def dhav1w_highspeed_run_trot_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``new`` env + Stage 5 + the Hound recipe, diagonal-trot guidance at speed."""
    return _highspeed_run_env_cfg(play, gait="trot")


def dhav1w_highspeed_run_bound_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``new`` env + Stage 5 + the Hound recipe, bound guidance at speed."""
    return _highspeed_run_env_cfg(play, gait="bound")
