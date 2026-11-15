"""dhav1w ``highspeed_stride3_gait_sprint10_speed4`` env: keep Speed2
``model_700``'s speed and make it robust to payload, pushes and random rough
ground. Warm start from Speed2 ``model_700``.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed4-Dhav1w-Phase3``
(12-frame actor, ``highspeed_stride3_gait_sprint10_speed_rl_cfg.py``). Builds on
:func:`.highspeed_stride3_gait_sprint10_speed3_env_cfg.dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg`
(envelope that follows the measured speed, stronger launch) and changes:

Why (repo ``docs/doc.md`` section 39):

* Speed3's at-cap speed of the nominal robots fell 6.65 -> ~6.25 and stayed
  there for 300 iterations while its stride penalties never shrank (-0.23 /
  -0.19): the gait did not flatten, it only paid. The stride terms go.
* the team asks for: payload and push at this speed; no slopes or stairs;
  random rough 30-40 % of training.
* ``model_700`` on rough strips: 4-5 m/s and 20-85 m sideways drift with a
  constant-sign yaw (+20-36 deg on every random-rough run). It trained 12 %
  rough, paid only up to a 5.0 m/s cap there (obstacles 4.5), with a weak
  heading term (-1) and a +-1 N.m yaw disturbance.

S. STRIDE TERMS OFF
S1. ``airborne_share_excess`` removed; ``stance_brake_power`` -0.5 -> -0.25
    (kept, half: landing cost with payload); ``soft_landing`` stays -0.004.
T. TERRAIN
T1. Slopes and stairs removed (and their stick / yaw caps and promotion bar).
    flat 0.55, random rough 0.38, obstacles 0.07.
T2. Rough noise 0.5-6 cm (was 5 cm max).
T3. Reward speed caps start higher: rough 5.0 -> 6.0, obstacles 4.5 -> 5.0
    (still raised only while falls <= 5 % and speed >= 80 % of the cap).
P. PAYLOAD (ramped, so the policy does not hedge from iteration 0 as in Speed3)
P1. 0-10 kg on 70 % of the robots (``zero_frac`` 0.30), corners 0.3.
P2. Whole-robot COM box x 0.6, the shift severity ramped 0.5 -> 1 over 800
    iterations.
D. PUSH AND HEADING
D1. Pushes 100-250 N for 0.1 s (problem statement: 250 N), no relax at speed.
D2. Yaw moment +-1 -> +-3 N.m.
D3. ``heading_hold`` -1 -> -2.5 (the Sprint10 H2 value).
E. ENVELOPE BY RATIO (replaces Speed3's ``speed_envelope_follow``)
E1. :func:`curriculums.speed_envelope_ratio`: +0.2 m/s every 100 iterations
    while the nominal at-cap robots (<= 2 kg, mu >= 0.5, flat, command within
    0.5 of the top) reach >= 80 % of their command in training and at-cap
    falls stay < 30 %; start 7.8, max 9.5. Speed3's absolute rule froze at
    7.8: its training speed reads ~1.3 m/s under the stand-in (6.2 vs 7.6),
    so ``v_top + 0.5`` never passed the start.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc

from .highspeed_stride3_gait_sprint4_env_cfg import _STEPS_PER_IT
from .highspeed_stride3_gait_sprint10_speed3_env_cfg import dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg

# S
_BRAKE_WEIGHT = -0.25
# T
_TERRAIN = {"flat": 0.55, "random_rough": 0.38, "obstacles": 0.07}
_ROUGH_NOISE = (0.005, 0.06)
_CAPS = {"random_rough": (6.0, 9.0), "obstacles": (5.0, 9.0)}
# P
_PAYLOAD_MASS = (0.0, 10.0)
_COM_SCALE = 0.6
_PAYLOAD_CORNER_FRAC = 0.3
_PAYLOAD_SEVERITY_START, _PAYLOAD_RAMP_IT = 0.5, 800
# E
_ENV_START, _ENV_MAX, _ENV_STEP, _ENV_PERIOD_IT = 7.8, 9.5, 0.2, 100
_ENV_RATIO_UP, _ENV_BAND, _ENV_FALL_MAX = 0.80, 0.5, 0.30
# D
_PUSH = (100.0, 250.0)
_YAW_MOMENT = (-3.0, 3.0)
_HEADING_WEIGHT = -2.5


def dhav1w_highspeed_stride3_gait_sprint10_speed4_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_speed3_env_cfg(
        play=play, payload_mass=_PAYLOAD_MASS, com_scale=_COM_SCALE, corner_frac=_PAYLOAD_CORNER_FRAC)
    R = cfg.rewards

    def set_weight(name: str, old: float, new: float) -> None:
        assert R[name].weight == old, (name, R[name].weight)
        R[name].weight = new

    # ================= S: stride terms off =================
    R.pop("airborne_share_excess")
    set_weight("stance_brake_power", -0.5, _BRAKE_WEIGHT)

    # ================= D3: heading =================
    set_weight("heading_hold", -1.0, _HEADING_WEIGHT)

    # ================= T: terrain =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        for name in ("hf_pyramid_slope", "hf_pyramid_slope_inv", "stairs"):
            gen.sub_terrains.pop(name)
        assert set(_TERRAIN) == set(gen.sub_terrains), sorted(gen.sub_terrains)
        for name, p in _TERRAIN.items():
            gen.sub_terrains[name].proportion = p
        gen.sub_terrains["random_rough"].noise_range = _ROUGH_NOISE
    twist = cfg.commands["twist"]             # per-column stick caps named the removed stairs column
    for attr in ("terrain_speed_caps", "terrain_yaw_caps"):
        caps = getattr(twist, attr, None)
        if caps:
            setattr(twist, attr, {k: v for k, v in caps.items() if k in _TERRAIN})
    if "terrain_levels" in cfg.curriculum:
        tl = cfg.curriculum["terrain_levels"].params
        tl["promote_ratio_by_terrain"] = {k: v for k, v in tl.get("promote_ratio_by_terrain", {}).items()
                                          if k in _TERRAIN}
    tt = cfg.commands["twist_target"]
    assert set(tt.caps) == set(_CAPS), tt.caps
    tt.caps = dict(_CAPS)

    if play:
        return cfg

    # ================= P: payload ramp =================
    pl = cfg.events["payload"]
    pl.params = {**pl.params, "severity_start": _PAYLOAD_SEVERITY_START,
                 "ramp_steps": _PAYLOAD_RAMP_IT * _STEPS_PER_IT}

    # ================= D1 / D2: pushes, yaw moment =================
    push = cfg.events["push_force"]
    push.params = {**push.params, "force_magnitude": _PUSH, "push_relax": 0.0}
    ym = cfg.events["yaw_moment"]
    ym.params = {**ym.params, "torque_range": _YAW_MOMENT}

    # ================= E: envelope by ratio =================
    cfg.curriculum.pop("speed_envelope")
    cfg.curriculum["speed_envelope"] = CurriculumTermCfg(
        func=xc.speed_envelope_ratio,
        params={"command_name": "twist", "start_hi": _ENV_START, "max_hi": _ENV_MAX, "step": _ENV_STEP,
                "ratio_up": _ENV_RATIO_UP, "band": _ENV_BAND,
                "period_steps": _ENV_PERIOD_IT * _STEPS_PER_IT, "fall_max": _ENV_FALL_MAX,
                "rough_columns": ("random_rough", "obstacles"), "columns": ("flat",),
                "max_payload_kg": 2.0, "min_friction": 0.5})
    sl = cfg.curriculum["speed_levels"]
    sl.params = {**sl.params, "x_max": _ENV_MAX}
    return cfg
