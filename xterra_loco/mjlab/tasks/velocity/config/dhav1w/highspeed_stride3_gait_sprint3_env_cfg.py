"""dhav1w ``highspeed_stride3_gait_sprint3`` env: ``highspeed_stride3_gait_sprint2``
pushed to 6 m/s and made more efficient (Run 1 of the 9 Nov plan).

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint3-Dhav1w-Phase3``
(``highspeed_stride3_gait_sprint3_rl_cfg.py``). Same actor / critic observations,
actions, network and deploy contract as gait_sprint2: gait_sprint2 ``model_1400``
warm-starts as is. Builds on
:func:`.highspeed_stride3_gait_sprint2_env_cfg.dhav1w_highspeed_stride3_gait_sprint2_env_cfg`.
Plan: project docs ``claude/sprint3-plan.md`` (Run 1 = groups G0-G2; the hardware
and grass groups G3-G4 are Run 2).

gait_sprint2 model_1400 (proxy 5.66 m/s, 100 m 19.0 s, 23/23, stall guard PASS,
yaw at speed 0.87): flat steady 5.54 m/s, dash CoT 0.65 (E/mgd, |tau qdot| summed
over 16 joints; ~0.25 of it is wheel friction / damping / rolling that no policy
can remove, ~0.40 the legs), and its exploration std pinned at the 0.35 cap with
zero gradient (std freeze, see ``xterra_loco/mjlab/rl/std_unfreeze.py``).

G0. TOOLING (no reward change)
G0a. Std unfreeze on load (runner, all tasks): entries above the cap -> 0.9 x cap.
G0b. Eval-dash lane (``XTerraSprint3VelocityCommand``): 15 % of the at-rest
     episode starts on flat hold one straight U(5.5, 6.5) m/s command for the
     whole episode, the evaluator's 100 m dash. Logged as
     ``Metrics/twist/evaldash_v_sum / Metrics/twist/evaldash_cnt`` = mean forward
     speed over the first 18 s: the checkpoint-selection signal.
G0c. ``deploy.yaml`` ``twist_command.lin_vel_x`` is the trained envelope
     (``mjlab_writer.twist_envelope``): [-1, 6.5] here, not the [-1, 4.6] start box.
G1. SPEED
G1a. ``wheel_brake`` -1e-3 -> -3e-3 (Soumil Run 4: at -1e-3 dragging two loaded
     front wheels at 2 m/s skid cost ~0.04 per sprint step against ~4.9 of
     ``sprint_speed``; his fast checkpoints trot with the front wheels airborne
     ~50 %, the slow ones drag them nose-down). Also less braking energy.
G1b. Speed exam ceiling ``x_max`` 6.0 -> 6.5, full-launch step starts
     U(3.5, 6.0) -> U(3.5, 6.5): 6 m/s is no longer the edge of training.
     (``directional_progress`` max rate is 7.0 and the dash range already 6.5.)
G2. COST OF TRANSPORT
G2a. ``energy_eff_run`` weight 0.25 -> 1.5, ``cot_scale`` 0.8 -> 0.5. The bounded,
     tracking-gated bonus ``K_track exp(-CoT / s)`` (AER) had ~0.14 of gradient
     per unit CoT against 2.0 per m/s of ``sprint_speed``: invisible at speed.
     Now ~1.6 per unit CoT at CoT 0.6, still ~8 % of the sprint pay in level.
     It cannot be bought by slowing down: CoT divides by the COMMANDED speed and
     is tracking-gated, and the measured CoT barely changes near the top
     (0.63 at 4.5 m/s, 0.65 at 5.5); only a cheaper stride earns it.

Unchanged: everything in gait_sprint2 (evaluator contact, Sprint reweighting,
progress cap 1.0 + overspeed, lateral slip, step-start lane shares, motor and
ground randomisation, block dashes, no CaT, mirror actor).
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp.commands import (
    XTerraSprint3VelocityCommandCfg,
    XTerraSprintVelocityCommandCfg,
)

from .highspeed_stride3_gait_sprint2_env_cfg import dhav1w_highspeed_stride3_gait_sprint2_env_cfg

# G0b
_REL_EVALDASH_ENVS = 0.15
_EVALDASH_RANGE = (5.5, 6.5)       # [m/s]
_EVALDASH_TERRAINS = ("flat",)
_EVALDASH_WINDOW_S = 18.0
# G1
_WHEEL_BRAKE_WEIGHT = -3.0e-3
_X_MAX = 6.5                       # [m/s]
_STEP_RANGE_HI = (3.5, 6.5)        # [m/s]
# G2
_ENERGY_RUN_WEIGHT = 1.5
_ENERGY_RUN_COT = 0.5


def dhav1w_highspeed_stride3_gait_sprint3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """gait_sprint2 + std unfreeze, eval-dash lane, 3x wheel brake, 6.5 m/s
    ceiling, stronger bounded energy bonus at speed."""
    cfg = dhav1w_highspeed_stride3_gait_sprint2_env_cfg(play=play)
    R = cfg.rewards

    # ================= G1a: dragging wheels cost 3x =================
    brake = R["wheel_brake"]
    assert brake.weight == -1.0e-3, brake.weight
    brake.weight = _WHEEL_BRAKE_WEIGHT

    # ================= G2a: energy at speed =================
    eff = R["energy_eff_run"]
    assert eff.weight == 0.25 and eff.params.get("cot_scale") == 0.8, (eff.weight, eff.params)
    eff.weight = _ENERGY_RUN_WEIGHT
    eff.params = {**eff.params, "cot_scale": _ENERGY_RUN_COT}

    if play:
        return cfg

    # ================= G1b: 6.5 m/s ceiling =================
    speed = cfg.curriculum["speed_levels"]
    assert speed.params.get("x_max") == 6.0, speed.params.get("x_max")
    speed.params = {**speed.params, "x_max": _X_MAX}
    prog = R["directional_progress"]
    assert prog.params["max_progress_rate"] >= _X_MAX, prog.params

    # ================= G0b: eval-dash lane (command class swap, fields kept) =================
    old = cfg.commands["twist"]
    assert type(old) is XTerraSprintVelocityCommandCfg, type(old)
    assert max(old.dash_range) >= _X_MAX, old.dash_range
    cfg.commands["twist"] = XTerraSprint3VelocityCommandCfg(
        **{f.name: getattr(old, f.name) for f in dataclasses.fields(old)},
        rel_evaldash_envs=_REL_EVALDASH_ENVS,
        evaldash_range=_EVALDASH_RANGE,
        evaldash_terrains=_EVALDASH_TERRAINS,
        evaldash_window_s=_EVALDASH_WINDOW_S,
    )
    twist = cfg.commands["twist"]
    assert twist.step_range_hi == (3.5, 6.0), twist.step_range_hi
    twist.step_range_hi = _STEP_RANGE_HI
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    assert gen is not None and all(t in gen.sub_terrains for t in _EVALDASH_TERRAINS), \
        "eval-dash column missing"

    return cfg
