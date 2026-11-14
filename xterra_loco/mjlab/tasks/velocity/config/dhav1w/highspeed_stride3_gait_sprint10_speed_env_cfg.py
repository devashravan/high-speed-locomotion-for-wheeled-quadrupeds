"""dhav1w ``highspeed_stride3_gait_sprint10_speed`` env: the SPEED PROBE. One run
that answers "can this robot, with the official motor constants, run 8+ m/s
with our network and gait family?" by removing everything that held the speed
back in sprint4-9, and nothing that keeps it physical.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed-Dhav1w-Phase3``
(12-frame actor, ``highspeed_stride3_gait_sprint10_speed_rl_cfg.py``). Warm start
from Sprint9 ``model_2999``. Builds on
:func:`.highspeed_stride3_gait_sprint9_env_cfg.dhav1w_highspeed_stride3_gait_sprint9_env_cfg`.
Reasons: repo ``docs/doc.md`` section 36. Motor constants, kp / kd, action scales,
joint limits, observations and the deploy contract are untouched: a speed
reached here is a speed under xTerra's characterisation.

What held the speed at ~6.4 m/s (sprint4 6.49, S5 6.68, S6 6.36, S8 6.44, S9 6.1):

* the stick never asked for more than 6.6-7.5 m/s, and Sprint9's measured
  envelope never left 6.9;
* the calf motor ran at ~85 % of its no-load speed with a penalty from 80 %
  (``calf_speed_reserve`` u0 0.8), the thigh at ~31 %;
* the stance-stroke pay stopped at a 4.5 m/s leg stroke (8 m/s needs ~5);
* stride frequency was charged above 4.2 Hz;
* the base height was held at 0.44 m at speed, so the legs could not straighten;
* a CoT reward (1.5) paid for running slower, and a trot reward (0.6) for one
  particular gait;
* the full worst-case randomisation made the policy cautious.

V. VELOCITY
V1. Envelope top on a FIXED schedule (:func:`curriculums.speed_envelope_schedule`):
    6.8 m/s, +0.2 every 100 iterations to 9.5 (paused while the at-cap fall
    share is >= 15 %). Dash, eval-dash, step-high, cruise (1.0-top) and
    rough-dash lanes all follow it.
V2. More dashes: dash episodes 0.35 -> 0.55, eval dashes (standing start,
    one straight command) 0.15 -> 0.30, standing 0.2 -> 0.1, step starts
    0.25 -> 0.15.
V3. Pay: ``sprint_speed`` 1 -> 3 (``v_ceiling`` 9.5, still capped at the command),
    ``directional_progress`` rate 9.5 -> 10, ``overspeed`` -4 -> -1.
M. MOTORS AT 90 %
M1. ``calf_speed_reserve`` u0 0.8 -> 0.9 and a new ``thigh_speed_reserve``
    (same term, thigh joints, u0 0.9, -1.0): both motors free up to 90 % of
    their no-load speed, charged only beyond.
M2. ``stance_stroke`` stroke cap 4.5 -> 6.0 m/s; ``touchdown_cycle`` stride
    limit 4.2 -> 5.0 Hz.
G. GAIT FREEDOM
G1. ``base_height`` relaxed fully at speed (0.5 -> 1.0): the policy may run
    taller than 0.44 m (the 8 m/s budget needs a ~0.40 m stance leg).
G2. ``diag_touchdown_sync_rate`` 0.6 -> 0.2; ``energy_eff_run`` 1.5 -> 0.5.
D. MILD WORLD (speed first; robustness comes back in the next stage)
D1. Terrain: flat 0.78, rough 0.12 (5 cm), obstacles / slopes / stairs 0.02-0.04.
D2. Payload 0-10 kg, whole-robot COM shift x 0.3 of the problem-statement box
    (+-2 / +-2 / +4 cm, the eval-v3 reading), corners 0.2.
D3. Latency 0-20 ms held 5 s; motors torque and speed x0.95-1.05;
    wheel friction 0.6-1.2; pushes 50-150 N; yaw moment +-1 N.m.
Kept: fall penalty, 55 deg cut, self-contact termination, CaT (calf stop,
hip tuck, tilt, wheel gap), calf end stop, real joint limits.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint9_env_cfg import dhav1w_highspeed_stride3_gait_sprint9_env_cfg

# V
_ENV_START, _ENV_MAX, _ENV_STEP, _ENV_PERIOD_IT = 6.8, 9.5, 0.2, 100
_ENV_FALL_MAX = 0.15
_REL = {"rel_dash_envs": 0.55, "rel_evaldash_envs": 0.30, "rel_standing_envs": 0.10, "rel_step_envs": 0.15}
_SPRINT_WEIGHT, _V_CEILING = 3.0, 9.5
_PROGRESS_RATE = 10.0
_OVERSPEED_WEIGHT = -1.0
# M
_SPEED_RESERVE_U0 = 0.9
_STROKE_CAP = 6.0                       # [m/s]
_STRIDE_F_MAX = 5.0                     # [Hz]
# G
_BASE_HEIGHT_RELAX = 1.0
_SYNC_WEIGHT = 0.2
_EFF_RUN_WEIGHT = 0.5
# D
_TERRAIN = {"flat": 0.78, "random_rough": 0.12, "obstacles": 0.04, "hf_pyramid_slope": 0.02,
            "hf_pyramid_slope_inv": 0.02, "stairs": 0.02}
_ROUGH_NOISE = (0.005, 0.05)
_PAYLOAD_MASS = (0.0, 10.0)
_COM_SCALE = 0.3
_PAYLOAD_CORNER_FRAC = 0.2
_MAX_LAG = 4                            # physics steps = 20 ms
_MOTOR = (0.95, 1.05)
_FRICTION = (0.6, 1.2)
_PUSH = (50.0, 150.0)
_YAW_MOMENT = (-1.0, 1.0)


def dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg(play: bool = False, env_start: float = _ENV_START,
                                                        env_fall_max: float = _ENV_FALL_MAX) -> ManagerBasedRlEnvCfg:
    """Sprint9 (12 frames) + V (velocity) + M (motors to 90 %) + G (gait freedom)
    + D (mild world). ``env_start`` / ``env_fall_max``: envelope start and the
    at-cap fall share that pauses it (stage 2: 7.2 / 0.30)."""
    cfg = dhav1w_highspeed_stride3_gait_sprint9_env_cfg(play=play)
    R = cfg.rewards

    def set_weight(name: str, old: float, new: float) -> None:
        assert R[name].weight == old, (name, R[name].weight)
        R[name].weight = new

    # ================= V3: pay =================
    set_weight("sprint_speed", 1.0, _SPRINT_WEIGHT)
    R["sprint_speed"].params = {**R["sprint_speed"].params, "v_ceiling": _V_CEILING}
    R["directional_progress"].params = {**R["directional_progress"].params, "max_progress_rate": _PROGRESS_RATE}
    set_weight("overspeed", -4.0, _OVERSPEED_WEIGHT)

    # ================= M1: motors to 90 % of no-load =================
    calf = R["calf_speed_reserve"]
    assert calf.params["u0"] == 0.8, calf.params
    calf.params = {**calf.params, "u0": _SPEED_RESERVE_U0}
    thigh_asset = dataclasses.replace(
        calf.params["asset_cfg"], joint_names=tuple(f"{l}_thigh_joint" for l in ("FL", "FR", "RL", "RR")),
        joint_ids=slice(None))
    R["thigh_speed_reserve"] = RewardTermCfg(func=calf.func, weight=calf.weight,
                                             params={**calf.params, "asset_cfg": thigh_asset})

    # ================= M2: stroke and stride limits =================
    ss = R["stance_stroke"]
    assert ss.params["s_max"] == 4.5, ss.params
    ss.params = {**ss.params, "s_max": _STROKE_CAP}
    tc = R["touchdown_cycle"]
    assert tc.params["f_max"] == 4.2, tc.params
    tc.params = {**tc.params, "f_max": _STRIDE_F_MAX}

    # ================= G: gait freedom =================
    bh = R["base_height"]
    assert bh.params["_relax"] == 0.5, bh.params
    bh.params = {**bh.params, "_relax": _BASE_HEIGHT_RELAX}
    set_weight("diag_touchdown_sync_rate", 0.6, _SYNC_WEIGHT)
    set_weight("energy_eff_run", 1.5, _EFF_RUN_WEIGHT)

    # ================= D3: latency 0-20 ms =================
    art = cfg.scene.entities["robot"].articulation
    art.actuators = tuple(dataclasses.replace(a, delay_max_lag=_MAX_LAG) for a in art.actuators)

    # ================= D1: terrain =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        assert set(_TERRAIN) == set(gen.sub_terrains), sorted(gen.sub_terrains)
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p
        gen.sub_terrains["random_rough"].noise_range = _ROUGH_NOISE

    if play:
        return cfg

    # ================= D2 / D3: mild randomisation =================
    pl = cfg.events["payload"]
    pl.params = {**pl.params, "mass_range": _PAYLOAD_MASS,
                 "shift_x": tuple(_COM_SCALE * v for v in pl.params["shift_x"]),
                 "shift_y": tuple(_COM_SCALE * v for v in pl.params["shift_y"]),
                 "shift_z": tuple(_COM_SCALE * v for v in pl.params["shift_z"]),
                 "corner_frac": _PAYLOAD_CORNER_FRAC, "severity_start": 1.0, "ramp_steps": 0}
    mot = cfg.events["motor_strength"]
    mot.params = {**mot.params, "torque_range": _MOTOR, "speed_range": _MOTOR}
    cfg.events["foot_friction"].params["ranges"] = _FRICTION
    push = cfg.events["push_force"]
    push.params = {**push.params, "force_magnitude": _PUSH}
    ym = cfg.events["yaw_moment"]
    ym.params = {**ym.params, "torque_range": _YAW_MOMENT}

    # ================= V1 / V2: commands =================
    twist = cfg.commands["twist"]
    for k, v in _REL.items():
        setattr(twist, k, v)
    cfg.curriculum.pop("speed_envelope")
    cfg.curriculum["speed_envelope"] = CurriculumTermCfg(
        func=xc.speed_envelope_schedule,
        params={"command_name": "twist", "start_hi": env_start, "max_hi": _ENV_MAX, "step": _ENV_STEP,
                "period_steps": _ENV_PERIOD_IT * _STEPS_PER_IT, "fall_max": env_fall_max,
                "rough_columns": ("random_rough", "obstacles")},
    )
    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "x_max": _ENV_MAX}
    return cfg


# Stage 2 of the probe (15 Nov). Stage 1 model_700: 100 m slam 16.0 s, holds
# 7.07 m/s at a 7.0 command and 7.11 at 7.5, 0 falls (stand-in, worst worlds),
# but the envelope sat at 7.0 from iteration 110: the at-cap fall share
# (0.15-0.23 at every step check) paused it. Warm start from stage 1's latest
# checkpoint; the envelope starts where the robot already is and pauses only
# above 30 % at-cap falls.
_STAGE2_START = 7.2
_STAGE2_FALL_MAX = 0.30


def dhav1w_highspeed_stride3_gait_sprint10_speed2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    return dhav1w_highspeed_stride3_gait_sprint10_speed_env_cfg(
        play=play, env_start=_STAGE2_START, env_fall_max=_STAGE2_FALL_MAX)
