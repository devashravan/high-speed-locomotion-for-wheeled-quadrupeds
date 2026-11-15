"""dhav1w ``highspeed_stride3_gait_sprint10_robust`` env (Robust7.7): make the
fastest checkpoint pass the hidden-gate stand-in without losing its speed.
Warm start from Speed6 ``model_1000`` (7.76 m/s held at an 8.5 command, best
1 s 7.81, 100 m 14.60 s; proxy gate FAIL on ``terrain_curbs_v1``).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust-Dhav1w-Phase3``
(teacher anchor, ``highspeed_stride3_gait_sprint10_robust_rl_cfg.py``) and
``...Sprint10RobustNoAnchor...`` (same env, plain CaT PPO: the ablation).
12-frame actor. Builds on
:func:`.highspeed_stride3_gait_sprint10_speed6_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg`.
Motor constants, kp / kd, action scales, joint limits, actor observations
and the deploy contract are untouched. Reasons: repo ``docs/doc.md``
section 49, project doc ``claude/robust-at-7p7-plan.md``.

Why: the Speed line trained a world milder than the stand-in on every axis
(push 50-150 N vs 250 N; payload 5-11 kg at 0.6 of the COM box vs 10/15 kg
at the full corners; friction >= 0.6 vs 0.4 (grass 0.4-0.6); motors
x0.95-1.05 vs x0.85-1.10; latency <= 20 ms vs 40 ms), obstacles were only
met at speed (the curb stall at 1 m/s), and yaw at top speed tracks 4-12 %.
Hardening the whole world slows the policy (README: "too much DR ... means
slow"; Speed4: -0.4-0.6 m/s with 10 kg). So the world is split instead.

L. LANES (``domain_randomization.lane_index``, fixed per env)
   0 speed 40 %: the Speed6 world, unchanged.
   1 grass 15 %: wheel friction 0.6-1.2 -> 0.4-0.6, rolling 0.005-0.02 ->
     0.015-0.025 m, contact time constant 0.02-0.035 -> 0.03-0.04 s.
   2 payload 15 %: 5-11 kg at 0.6 of the COM box (corners 0.3) -> 0-15 kg at
     the full +-7 / +-7 / +14 cm box (corners 0.5); yaw moment +-1 -> +-4 N.m.
   3 push 15 %: 50-150 N -> 150-300 N for 0.1 s.
   4 turn 15 %: dash segments turn inside the yaw envelope (3.5 m/s^2 /
     v); yaw-tracking reward x3.
   Lanes 1-4 also: motors x0.95-1.05 -> torque x0.85-1.10 / speed
     x0.90-1.10, latency 0-20 -> 0-40 ms, friction 0.6-1.2 -> 0.5-1.2
     (grass: its own range).
   Each lane's randomisation moves from the Speed6 range (severity 0) to the
   stand-in range (severity 1); ``curriculums.robust_lanes`` raises a lane's
   severity by 0.1 per window while its fall share is <= 8 % and lowers it
   above 20 % (ADR-style, one axis per lane).
F. FEASIBLE-SPEED PAY: the reward-side command (``twist_target``) caps the
   speed paid in lanes 1-3 (start 6.0 / 6.0 / 7.0 m/s, up to 9.0), raised by
   0.25 while the lane keeps up without falling, lowered when it falls. The
   stick (actor input) is untouched.
C. LOW-SPEED CURBS: two new terrain columns, pyramid stairs up and down with
   1.0 m treads and 4-12 cm risers (difficulty), 5 % each (flat 0.78 ->
   0.68); the stick is capped at 2.0 m/s there. A new ``stall`` penalty
   (-2.0): commanded >= 0.5 m/s and the speed along the command below 30 %
   of it (1 s EMA) after 2 s (Chamorro et al., ICRA 2024).
A. ANCHOR: observation group ``anchor`` (read by no network): 1 on speed-lane
   envs spawned on flat with a stick >= 4 m/s; ``rl/anchor_ppo.py`` keeps the
   policy close to the warm-start policy there.
E. ENVELOPE: measured on the speed lane only (``lane_fracs``).
Kept: every Speed6 reward, CaT (calf stop, hip tuck, tilt, wheel gap), the
fall penalty, the self-contact termination.
Not done here: IMU mount tilt / gyro bias (the actor obs noise is a plain
uniform cfg written to deploy.yaml; a constant bias needs a noise-model
change there). The stand-in measures it.
"""

import dataclasses

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.terrains import BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg

from xterra_loco.mjlab.tasks.velocity.mdp import commands as xcmd
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint10_speed6_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg

ANCHOR_GROUP = "anchor"

# L
LANE_NAMES = ("speed", "grass", "payload", "push", "turn")
LANE_FRACS = (0.40, 0.15, 0.15, 0.15, 0.15)
SPEED, GRASS, PAYLOAD, PUSH, TURN = range(5)
_ROBUST = (GRASS, PAYLOAD, PUSH, TURN)
_MOTOR_TORQUE, _MOTOR_TORQUE_HARD = (0.95, 1.05), (0.85, 1.10)
_MOTOR_SPEED, _MOTOR_SPEED_HARD = (0.95, 1.05), (0.90, 1.10)
_LAG, _LAG_HARD = 4, 8                       # physics steps of 5 ms: 20 / 40 ms
_FRICTION, _FRICTION_HARD = (0.6, 1.2), (0.5, 1.2)
_GRASS_FRICTION_HARD = (0.4, 0.6)
_TIMECONST, _TIMECONST_HARD = (0.02, 0.035), (0.03, 0.04)
_ROLLING, _ROLLING_HARD = (0.005, 0.02), (0.015, 0.025)
_PAYLOAD_MASS, _PAYLOAD_MASS_HARD = (5.0, 11.0), (0.0, 15.0)
_COM_SCALE, _COM_SCALE_HARD = 0.6, 1.0
_CORNER, _CORNER_HARD = 0.3, 0.5
_ZERO, _ZERO_HARD = 0.3, 0.1
_YAW_MOMENT_HARD = (-4.0, 4.0)
_PUSH_HARD = (150.0, 300.0)
_TURN_MIN_FRAC = 0.4
_TURN_YAW_SCALE = 3.0
_SEV_PERIOD_IT = 50
# F
_LANE_CAPS = {GRASS: (6.0, 9.0), PAYLOAD: (6.0, 9.0), PUSH: (7.0, 9.0)}
# C
_TERRAIN = {"flat": 0.68, "random_rough": 0.14, "obstacles": 0.08, "curbs": 0.05, "curbs_inv": 0.05}
_CURB_RISER = (0.04, 0.12)                   # [m] by difficulty
_CURB_TREAD = 1.0                            # [m]
_CURB_STICK_CAP = 2.0                        # [m/s]
_STALL_WEIGHT = -2.0
# A
_ANCHOR_V_MIN = 4.0


def _wrap_lane_scaled(term: RewardTermCfg, lanes: tuple[int, ...], scale: float) -> None:
    """Wrap ``term`` in :func:`rewards.lane_scaled` (value x ``scale`` on ``lanes``)."""
    assert "_linner" not in term.params, "already lane-scaled"
    term.params = {"_linner": f"{term.func.__module__}.{term.func.__qualname__}",
                   "_lfracs": LANE_FRACS, "_llanes": tuple(lanes), "_lscale": float(scale), **term.params}
    term.func = xr.lane_scaled


def dhav1w_highspeed_stride3_gait_sprint10_robust_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed6_env_cfg(play=play)
    R = cfg.rewards

    # ================= C: curb columns, stall =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        assert set(gen.sub_terrains) == {"flat", "random_rough", "obstacles"}, sorted(gen.sub_terrains)
        gen.sub_terrains["curbs"] = BoxPyramidStairsTerrainCfg(
            proportion=_TERRAIN["curbs"], step_height_range=_CURB_RISER, step_width=_CURB_TREAD,
            platform_width=2.0)
        gen.sub_terrains["curbs_inv"] = BoxInvertedPyramidStairsTerrainCfg(
            proportion=_TERRAIN["curbs_inv"], step_height_range=_CURB_RISER, step_width=_CURB_TREAD,
            platform_width=2.0)
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p
    R["stall"] = RewardTermCfg(func=xr.stall, weight=_STALL_WEIGHT,
                               params={"command_name": "twist_target", "v_min": 0.5, "ratio": 0.3,
                                       "tau_s": 1.0, "grace_s": 2.0})

    # ================= A: anchor mask =================
    assert ANCHOR_GROUP not in cfg.observations, list(cfg.observations)
    cfg.observations[ANCHOR_GROUP] = ObservationGroupCfg(
        terms={"mask": ObservationTermCfg(
            func=xo.anchor_mask,
            params={"lane_fracs": LANE_FRACS, "lanes": (SPEED,), "command_name": "twist",
                    "v_min": _ANCHOR_V_MIN, "columns": ("flat",)})},
        concatenate_terms=True,
        enable_corruption=False,
    )

    if play:
        return cfg

    # ================= L (turn): commands and yaw pay (training only: play keeps
    # its own command terms, lanes exist only in training) =================
    xcmd.upgrade_to_robust_command_cfg(cfg, lane_fracs=LANE_FRACS, turn_lanes=(TURN,),
                                       turn_min_frac=_TURN_MIN_FRAC)
    twist = cfg.commands["twist"]
    twist.terrain_speed_caps = {**(twist.terrain_speed_caps or {}), "curbs": _CURB_STICK_CAP,
                                "curbs_inv": _CURB_STICK_CAP}
    assert "curbs" not in twist.dash_terrains, twist.dash_terrains
    _wrap_lane_scaled(R["track_yaw_run"], (TURN,), _TURN_YAW_SCALE)

    # ================= F: per-lane reward-side caps =================
    old = cfg.commands["twist_target"]
    assert type(old) is xcmd.TerrainTargetVelocityCommandCfg, type(old)
    cfg.commands["twist_target"] = xcmd.LaneTargetVelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
        lane_fracs=LANE_FRACS, lane_caps=dict(_LANE_CAPS))

    # ================= L (latency): buffer room for 40 ms =================
    # New robot / articulation objects: the parent chain can hand back an
    # articulation shared with another cfg, and mutating it would change that one.
    robot = cfg.scene.entities["robot"]
    art = robot.articulation
    assert all(a.delay_max_lag == _LAG for a in art.actuators), [a.delay_max_lag for a in art.actuators]
    cfg.scene.entities["robot"] = dataclasses.replace(robot, articulation=dataclasses.replace(
        art, actuators=tuple(dataclasses.replace(a, delay_max_lag=_LAG_HARD) for a in art.actuators)))

    E = cfg.events
    # Speed-lane envs keep the uncapped 0-20 ms draw; lanes 1-4 go to 40 ms.
    E["lane_latency"] = EventTermCfg(
        func=xdr.lane_actuator_latency, mode="startup",
        params={"lane_fracs": LANE_FRACS, "lanes": _ROBUST, "max_lag": _LAG, "max_lag_hard": _LAG_HARD})

    # ================= L: per-lane randomisation (after the all-env events) =================
    mot = E["motor_strength"].params
    assert (tuple(mot["torque_range"]), tuple(mot["speed_range"])) == (_MOTOR_TORQUE, _MOTOR_SPEED), mot
    E["lane_motor"] = EventTermCfg(
        func=xdr.lane_motor_characterisation, mode="reset",
        params={"lane_fracs": LANE_FRACS, "lanes": _ROBUST, "torque_range": _MOTOR_TORQUE,
                "speed_range": _MOTOR_SPEED, "torque_range_hard": _MOTOR_TORQUE_HARD,
                "speed_range_hard": _MOTOR_SPEED_HARD,
                **({"asset_cfg": mot["asset_cfg"]} if "asset_cfg" in mot else {})})

    assert tuple(E["foot_friction"].params["ranges"]) == _FRICTION, E["foot_friction"].params
    soft = E["wheel_contact_softness"].params
    wheel_geoms = soft["asset_cfg"]
    ground = {"lane_fracs": LANE_FRACS, "friction_range": _FRICTION, "timeconst_range": _TIMECONST,
              "rolling_range": _ROLLING, "asset_cfg": wheel_geoms}
    E["lane_ground"] = EventTermCfg(
        func=xdr.lane_ground_contact, mode="reset",
        params={**ground, "lanes": (PAYLOAD, PUSH, TURN), "friction_range_hard": _FRICTION_HARD,
                "timeconst_range_hard": _TIMECONST, "rolling_range_hard": _ROLLING})
    E["lane_grass"] = EventTermCfg(
        func=xdr.lane_ground_contact, mode="reset",
        params={**ground, "lanes": (GRASS,), "friction_range_hard": _GRASS_FRICTION_HARD,
                "timeconst_range_hard": _TIMECONST_HARD, "rolling_range_hard": _ROLLING_HARD})

    pl = E["payload"].params
    assert tuple(pl["mass_range"]) == _PAYLOAD_MASS and abs(pl["shift_x"][1] - 0.07 * _COM_SCALE) < 1e-6, pl
    E["lane_payload"] = EventTermCfg(
        func=xdr.lane_payload, mode="reset",
        params={"lane_fracs": LANE_FRACS, "lanes": (PAYLOAD,), "mass_range": _PAYLOAD_MASS,
                "mass_range_hard": _PAYLOAD_MASS_HARD, "com_scale": _COM_SCALE, "com_scale_hard": _COM_SCALE_HARD,
                "corner_frac": _CORNER, "corner_frac_hard": _CORNER_HARD, "zero_frac": _ZERO,
                "zero_frac_hard": _ZERO_HARD, "asset_cfg": pl["asset_cfg"]})

    # Push and yaw moment are step events: replace them (same order: push first).
    push = E.pop("push_force")
    ym = E.pop("yaw_moment")
    assert tuple(push.params["force_magnitude"]) == (50.0, 150.0) and push.params["push_relax_start"] == 0.0, push.params
    E["push_force"] = EventTermCfg(
        func=xdr.lane_push_impulse, mode="step",
        params={"force_magnitude": push.params["force_magnitude"], "duration_s": push.params["duration_s"],
                "cooldown_s": push.params["cooldown_s"], "asset_cfg": push.params["asset_cfg"],
                "lane_fracs": LANE_FRACS, "lanes": (PUSH,), "force_magnitude_hard": _PUSH_HARD})
    E["yaw_moment"] = EventTermCfg(
        func=xdr.lane_yaw_moment, mode="step",
        params={"torque_range": ym.params["torque_range"], "zero_frac": ym.params["zero_frac"],
                "asset_cfg": ym.params["asset_cfg"], "lane_fracs": LANE_FRACS, "lanes": (PAYLOAD,),
                "torque_range_hard": _YAW_MOMENT_HARD})

    # ================= L / F: severity and lane caps =================
    cfg.curriculum["robust_lanes"] = CurriculumTermCfg(
        func=xc.robust_lanes,
        params={"lane_fracs": LANE_FRACS, "lanes": _ROBUST, "lane_names": LANE_NAMES,
                "command_name": "twist_target", "period_steps": _SEV_PERIOD_IT * _STEPS_PER_IT})

    # ================= E: envelope on the speed lane =================
    env_ = cfg.curriculum["speed_envelope"]
    assert env_.func is xc.speed_envelope_ratio, env_.func
    env_.params = {**env_.params, "lane_fracs": LANE_FRACS, "lanes": (SPEED,)}
    return cfg
