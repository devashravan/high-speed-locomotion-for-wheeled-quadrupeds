"""dhav1w wheel feed-forward VPIES ladder, Phase 4: toward 6 m/s with a longer,
faster stroke on all four legs.

Builds on :func:`.phase3_env_cfg_wff_vpies.dhav1w_phase3_wff_vpies_env_cfg`
(everything not listed below stays). Actor, critic and label groups are
untouched, so this phase warm-starts from a Phase 3 checkpoint (run 7's
model_600). Standalone: nothing is imported from the 4389 ladder.

Why. Every Phase 3 run stopped at 4.7-5.0 m/s, and a 6.0 m/s command gives
the same speed as 5.5 (4.98 against 4.93 m/s), so a higher ceiling alone does
nothing. Run 7's model_600 at 4.93 m/s, flat, plain MuJoCo, per physics step:

  - Sweep (body faster than a grounded axle): front 1.34 m/s, rear 1.88 m/s.
  - Axle speed over the ground while down: front 3.56 m/s, rear 3.03 m/s. A
    wheel only pushes below ~3.3 m/s (its motor's ceiling 14 (1 - w / 45) N m
    against its joint damping), and the front axles are above that for all of
    their stance.
  - Ground force, time-averaged: front -12 N, rear +12 N. The front legs
    brake as hard as the rear legs push; that balance is the top speed.
  - Stride 3.7 Hz, each wheel down ~60 ms of 270 ms, ground stroke 10 cm
    (front) / 18 cm (rear).
  - Knee speed 9-10 rad/s against a no-load speed of 9.52, on its
    torque-speed limit for 25-50 % of the swing. The thigh uses at most 8 of
    its 19 rad/s.

6 m/s needs every grounded axle at ~3 m/s over the ground, so a ~3 m/s sweep
on all four legs: over an 80-100 ms stance that is a 24-30 cm ground stroke,
with more of it from the thigh. The motors allow it with little margin
(~27 N m of the thigh's 28-40 at that speed, leg inertia 0.26 kg m^2 about the
hip), so 5.3-5.6 m/s is the likelier outcome.

Commands
  - Flat ceiling 6.0 m/s (``with_speed_target``: curriculum target, x /
    averaged-xy kernel widths, progress cap). A 10 s episode at 6 m/s covers
    ~51 m after the ~3 s it takes to get there, about the 50 m from a tile's
    centre to its edge.
  - Uneven and blocks keep Phase 3's ceilings (4.4 / 2.0 m/s): model_600
    already loses 0.3-0.5 m/s on uneven ground at 4.5-5.5 m/s commands, and
    the rough rows slid from ~14 to ~12 as speed rose.
  - Sprint lane 4.0-6.0 m/s (Phase 3: 3.5-5.5): commands below 4.0 are
    already under the flat cap. Shares unchanged (flat 0.5, uneven 0.3), so
    uneven sprint envs are still commanded past their column's ceiling.
Curriculum
  - Caps start at 4.4 / 4.2 / 1.2 m/s (flat / uneven / blocks), where run 7
    was at iteration 600. Phase 3's ceilings (5.5 / 4.4 / 2.0) were never
    reached, so starting there would only step the caps back down.
  - Promotion bars and the probe lane unchanged: the flat cap sat at
    4.4-4.8 m/s on a real 0.42-0.44 m/s error against the 0.35 m/s bar.
Rewards
  - ``stance_retraction`` +1.5, now ``stance_retraction_per_wheel``: each
    wheel is paid its own sweep while it is down (mean over all four, not
    over the grounded ones), and the sweep cap is 3.5 m/s (Phase 3: 2.0, which
    the rear already reached). At model_600's gait it pays about what Phase
    3's +0.5 did; a 3 m/s sweep on all four legs at a 0.3 duty pays ~1.35/s.
  - ``grounded_axle_overspeed`` -3.0 (Phase 3: -1.0, logged -0.08 against
    +0.26 for ``sprint_speed``, so front braking was nearly free).
  - ``leg_speed_reserve`` -0.3, new: ``joint_velocity_reserve`` on the leg
    joints, 0 below 80 % of each joint's no-load speed and 1 per joint at it. Moves the stroke from the knee to the thigh; at no-load speed a
    motor has no torque left on the robot either. Not speed-gated.
  - ``sprint_speed`` ceiling 6.0 (follows the target).
  - Unchanged: the fade and ``command_overspeed`` (overshoot),
    ``flat_orientation`` x4 at speed and strict ``base_height`` (run 6's lean
    bought only ~0.2 m/s), ``axle_under_hip``, the swing terms.
  - Held back: loosening ``action_rate`` / ``smoothness`` at speed. They are
    the largest penalties (-0.28 / -0.24) and grow with the stroke, but
    loosening them risks a jerkier gait; only if the front legs stop braking
    and speed still stalls.

Judge a run on the stride, not only the speed: front axle speed over the
ground below 3.3 m/s, front sweep past 2 m/s, front duty not falling (a
stronger axle penalty can also be met by keeping the front wheels in the
air), knee speed off its limit.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_wff_vpies import with_speed_target
from .env_cfgs import LEG_JOINT_NAMES
from .phase3_env_cfg_wff_vpies import dhav1w_phase3_wff_vpies_env_cfg

# ---- speed ----
_TARGET = 6.0  # m/s flat ceiling (Phase 3: 5.5)
_SPRINT_RANGE = (4.0, _TARGET)  # m/s; Phase 3: (3.5, 5.5)
# Where Phase 3's run 7 was at iteration 600 (model_600, the donor).
_START_CAPS = {"flat": 4.4, "uneven": 4.2, "blocks": 1.2}  # m/s

# ---- stroke ----
# Per m/s, mean over the four wheels; Phase 3: 0.5, mean over the grounded ones.
_STANCE_RETRACTION_WEIGHT = 1.5
_STANCE_RETRACTION_MAX_RATE = 3.5  # m/s of sweep paid; Phase 3: 2.0
_AXLE_OVERSPEED_WEIGHT = -3.0  # per m/s; Phase 3: -1.0
_LEG_SPEED_RESERVE_WEIGHT = -0.3  # per joint at its no-load speed
_LEG_SPEED_RESERVE_U0 = 0.8  # fraction of the no-load speed that is free
_LEG_SPEED_RESERVE_MAX_EXCESS = 1.5  # shoulder clamp: a back-driven joint can pass no-load


def dhav1w_phase4_wff_vpies_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase3_wff_vpies_env_cfg(play=play)

    # Phase 3's ceilings, before the new target replaces them: the rough
    # columns keep theirs.
    prev = cfg.curriculum["speed_terrain_levels"].params if not play else None
    prev_ceilings = (
        {name: float(prev["target"]) * float(frac) for name, frac in prev["column_fracs"].items()}
        if prev is not None
        else {}
    )

    # ================= speed target =================
    # Curriculum ceiling, x / averaged-xy kernel widths, progress cap.
    with_speed_target(cfg, _TARGET)
    energy = cfg.rewards["energy_eff"]
    energy.params = {**energy.params, "std_max": cfg.rewards["track_lin_vel_x"].params["std_max"]}

    # ================= rewards =================
    sprint = cfg.rewards["sprint_speed"]
    sprint.params = {**sprint.params, "v_ceiling": _TARGET}
    # Same sensor, axles, gate and fade margin as Phase 3's term.
    retraction = cfg.rewards["stance_retraction"]
    cfg.rewards["stance_retraction"] = RewardTermCfg(
        func=xr.stance_retraction_per_wheel,
        weight=_STANCE_RETRACTION_WEIGHT,
        params={**retraction.params, "max_rate": _STANCE_RETRACTION_MAX_RATE},
    )
    cfg.rewards["grounded_axle_overspeed"].weight = _AXLE_OVERSPEED_WEIGHT
    cfg.rewards["leg_speed_reserve"] = RewardTermCfg(
        func=xr.joint_velocity_reserve,
        weight=_LEG_SPEED_RESERVE_WEIGHT,
        params={
            "u0": _LEG_SPEED_RESERVE_U0,
            "max_excess": _LEG_SPEED_RESERVE_MAX_EXCESS,
            "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_JOINT_NAMES),
        },
    )

    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    if play:
        # The trained envelope (the viser joystick sizes its sliders from it).
        twist.ranges.lin_vel_x = (twist.ranges.lin_vel_x[0], _TARGET)
        return cfg

    # ================= commands: twist (training) =================
    twist.sprint_range = _SPRINT_RANGE

    # ================= curriculum =================
    params = cfg.curriculum["speed_terrain_levels"].params
    params["column_fracs"] = {
        **params["column_fracs"],
        **{name: prev_ceilings[name] / _TARGET for name in ("uneven", "blocks")},
    }
    params["start_cap_by_column"] = dict(_START_CAPS)

    return cfg
