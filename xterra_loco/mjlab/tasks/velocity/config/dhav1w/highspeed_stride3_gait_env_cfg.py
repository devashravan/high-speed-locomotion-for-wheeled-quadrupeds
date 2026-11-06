"""dhav1w ``highspeed_stride3_gait`` env: ``highspeed_stride3`` + a stride that
actually lifts its wheels (Soumil-style reward audit, docs/soumil_gap_analysis.md).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3``
(mirror-equivariant actor, Soumil's Phase3 Stage 4) and
``xTerra-Mjlab-Velocity-HighSpeedStride3Gait-Dhav1w-Phase3`` (the stride3
mirror augmentation instead: the ablation). Same observations, actions,
network and deploy contract as ``highspeed_stride3``, so a stride3 checkpoint
(``model_1500``) warm-starts as is. Builds on
:func:`.highspeed_stride3_env_cfg.dhav1w_highspeed_stride3_env_cfg`.

Why (stride3 model_1500, measured 7 Nov, docs/soumil_gap_analysis.md section
5): it runs a 3.8 Hz flying trot whose swings clear only 4.5 cm on flat
ground, 4.0 cm on 10 cm uneven ground and 3.2 cm with 10 kg (wheel-centre lift
per swing, MuJoCo); in the training terrain the terrain-relative clearance at
touchdown is p10 2.0 / p50 3.9 / p90 5.8 cm. (doc.md 13.3's "1.5-1.8 cm" was
the standard deviation of wheel height, not the lift.) On uneven ground the
knees and shins clip the bumps (``leg_terrain_contact`` is the largest
penalty), the hips sit at the ``hip_tuck`` edge and the rear calves run
25-70 mrad past their hard stop. The reward audit (Soumil's method,
reports/Stair gait analysis.md section 3): ``stance_stroke`` pays whatever the
swing height, ``swing_height`` charges a 6 cm lift as much as none (target
3 cm) and pays nothing for clearance, ``trot_gait`` is timing-only and any
lift counts as air, the calf terms charge the fold a higher step needs, and
the energy bonus is off at speed: nothing in the stride3 set asks for more
than the lowest swing that keeps the stroke going.

Every change below is scaled by the speed gate g (0 up to a 3.2 m/s command):
rolling, stairs and the low-speed behaviour see exactly the stride3 rewards.

G1. ``swing_height`` (cost, 3 cm target) -> ``swing_clearance`` (+3.0 x g): a
    positive per-touchdown pay ``clip(peak / 6 cm, 0, 1)``, terrain-relative
    (wheel bottom over the highest ground in its patch); air phases under
    40 ms (stance contact flicker) do not count as swings.
G2. ``stance_stroke`` -> ``stance_stroke_cleared``: each wheel's backward stroke
    is paid ``0.5 + 0.5 * clip(last swing clearance / 5 cm, 0, 1)``; forward
    sweeps on the ground are charged in full. ``trot_gait`` ->
    ``trot_gait_cleared``: paid only as far as the last swings cleared 5 cm.
    Target and gate sit just above today's p90 so the pay has a slope over the
    whole 2-6 cm range the policy uses now.
G3. ``energy_eff_run`` (+0.25 x g): the bounded, tracking-gated CoT bonus
    (Soumil Stage 2) kept at speed, rescaled to running CoT
    (``exp(-CoT / 0.8)``; the dash runs at CoT ~0.78). ``energy_eff`` itself
    stays off at speed (AER: a strong energy term collapses top speed).
G4. Hardware margins: ``calf_end_stop`` -10 -> -30 (still 41-48 mrad past the
    stop at -10), ``hip_tuck`` limit 0.2 -> 0.15 rad (hips parked at 0.18:
    narrow track on rough ground).
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .highspeed_run_env_cfg import _SPEED_V0, _SPEED_V1
from .highspeed_stride3_env_cfg import dhav1w_highspeed_stride3_env_cfg

_HEIGHT_SENSOR = "foot_terrain_patch"
_WHEEL_RADIUS = 0.086
# G1
_SWING_TARGET = 0.06           # [m] clearance at which the pay saturates
_SWING_WEIGHT = 3.0            # per touchdown (x dt): ~0.9/s at 15 landings/s
# G2
_CLEAR_GATE = 0.05             # [m] clearance that earns the full stroke / trot pay
_STROKE_FLOOR = 0.5
_TROT_FLOOR = 0.0
# G3
_ENERGY_RUN_WEIGHT = 0.25
_ENERGY_RUN_COT = 0.8
# G4
_CALF_STOP_WEIGHT = -30.0
_HIP_TUCK_LIMIT = 0.15


def dhav1w_highspeed_stride3_gait_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride3`` + clearance pay, clearance-gated stroke and trot,
    running energy bonus, tighter calf stop and hip tuck."""
    cfg = dhav1w_highspeed_stride3_env_cfg(play=play)
    R = cfg.rewards
    gate = {"v0": _SPEED_V0, "v1": _SPEED_V1}
    swing = {"height_sensor_name": _HEIGHT_SENSOR, "wheel_radius": _WHEEL_RADIUS}

    # ================= G1: pay for clearance =================
    old = R.pop("swing_height")
    assert old.func is xr.wheel_swing_height, old.func
    R["swing_clearance"] = RewardTermCfg(
        func=xr.swing_clearance, weight=_SWING_WEIGHT,
        params={"sensor_name": old.params["sensor_name"],
                "command_name": old.params["command_name"],
                **gate, **swing, "target_height": _SWING_TARGET},
    )

    # ================= G2: stroke and trot need a real swing =================
    stroke = R["stance_stroke"]
    assert stroke.func is xr.stance_stroke, stroke.func
    stroke.func = xr.stance_stroke_cleared
    stroke.params = {**stroke.params, **swing, "h_gate": _CLEAR_GATE, "floor": _STROKE_FLOOR}
    trot = R["trot_gait"]
    assert trot.func is xr.trot_gait, trot.func
    trot.func = xr.trot_gait_cleared
    trot.params = {**trot.params, **swing, "h_gate": _CLEAR_GATE, "floor": _TROT_FLOOR}

    # ================= G3: energy bonus at running speed =================
    eff = R["energy_eff"]
    assert eff.func is xr.speed_relaxed and eff.params["_relax"] == 1.0, eff.params
    inner = {k: v for k, v in eff.params.items() if not k.startswith("_")}
    cot = xr.cot_efficiency
    R["energy_eff_run"] = RewardTermCfg(
        func=xr.speed_gated, weight=_ENERGY_RUN_WEIGHT,
        params={"_inner": f"{cot.__module__}.{cot.__qualname__}", "_cmd": "twist",
                "_v0": _SPEED_V0, "_v1": _SPEED_V1, **inner, "cot_scale": _ENERGY_RUN_COT},
    )

    # ================= G4: hardware margins =================
    R["calf_end_stop"].weight = _CALF_STOP_WEIGHT
    R["hip_tuck"].params = {**R["hip_tuck"].params, "limit": _HIP_TUCK_LIMIT}

    return cfg
