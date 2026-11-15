"""dhav1w wheel feed-forward VPIES ladder, Phase 4: toward 6 m/s by making the
front thighs drive their stance sweep.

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
    brake as hard as the rear legs push; that balance is the top speed
    (~3.3-3.5 m/s plus the mean sweep).
  - Thigh torque in stance: rear +12..+27 N m, driving its 4.7 rad/s sweep;
    front -5..-10 N m against a 4.6 rad/s sweep. The ground drags the front
    leg back and its motor holds against it. Neither thigh uses more than
    26 of its 40 N m.

The same policy with a fixed torque added to chosen joints while that leg's
wheel is down (5.5 m/s command; power = thigh torque x speed in stance,
time-averaged, summed over both front legs):

    front thigh -10 N m              4.67 m/s   -17.2 W
    none                             4.93 m/s   -12.8 W
    front thigh +10 N m              5.15 m/s    -5.2 W
    front thigh +20 N m              5.34 m/s   +10.9 W   pitch -0.04 rad
    front thigh +30 N m              5.37 m/s   +19.3 W   pitch -0.10 rad
    front thigh +20, front knee +15  5.40 m/s   +14.4 W   pitch +0.02 rad
    rear thigh +10 N m               4.99 m/s

So the front thighs' stance torque is the lever, the rear legs are not the
limit, and the gain levels off near 5.4 m/s: 6 m/s is the ceiling offered, not
the expected result.

First run (2026-11-15_18-51-35, stopped at iteration 433), which this file
replaces: ``grounded_axle_overspeed`` -3.0, ``stance_retraction_per_wheel``
+1.5 (sweep cap 3.5 m/s) and a ``leg_speed_reserve`` -0.3 on the leg joints'
no-load speed. It lost speed: model_400 ran 4.74 m/s (donor 4.93), front
sweep 1.24 m/s, pitch -0.084 rad, base 3 cm lower, front axles 6 cm behind
their default, front thigh stance power -17.1 W. Speed earns ~2.4 per m/s
(progress, ``sprint_speed``, tracking) and the axle term charged ~1.8 of it
back at -3.0 (0.6 at -1.0), so slowing down and tucking the front legs were
the cheap ways out; a tucked leg is dragged harder. The knee stayed on its
speed limit (35 % of the swing) with the reserve term logging -0.02.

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
  - ``front_thigh_drive`` +0.02 per W, new: ``stance_thigh_power`` on the
    two front legs, each clamped at +-150 W, x the speed gate and the same
    fade past the command as ``stance_retraction``. Signed, so today's
    resisting stance is charged: the donor's gait scores -0.26/s and the
    +20 N m gait +0.22/s, about what the extra 0.4 m/s earns. Front legs
    only: the rear thighs already drive, and more rear torque added no speed.
  - ``sprint_speed`` ceiling 6.0 (follows the target).
  - Unchanged from Phase 3: ``stance_retraction`` (+0.5),
    ``grounded_axle_overspeed`` (-1.0), the fade and ``command_overspeed``
    (overshoot), ``flat_orientation`` x4 at speed and strict ``base_height``
    (they hold the nose-up pitch and crouch of the +30 N m row),
    ``axle_under_hip``, the swing terms.
  - Held back: loosening ``action_rate`` / ``smoothness`` at speed. They are
    the largest penalties (-0.28 / -0.24) and grow with the stroke, but
    loosening them risks a jerkier gait.

Judge a run on the stride, not only the speed: front thigh stance power
rising through zero, front thigh torque positive in stance, pitch and base
height held (within ~0.04 rad and ~1.5 cm of the donor), front axles not
drifting back from their default x.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .base_env_cfg_wff_vpies import with_speed_target
from .env_cfgs import LEG_ORDER
from .phase3_env_cfg_wff_vpies import dhav1w_phase3_wff_vpies_env_cfg

# ---- speed ----
_TARGET = 6.0  # m/s flat ceiling (Phase 3: 5.5)
_SPRINT_RANGE = (4.0, _TARGET)  # m/s; Phase 3: (3.5, 5.5)
# Where Phase 3's run 7 was at iteration 600 (model_600, the donor).
_START_CAPS = {"flat": 4.4, "uneven": 4.2, "blocks": 1.2}  # m/s

# ---- stroke ----
_FRONT_THIGH_DRIVE_WEIGHT = 0.02  # per W of front thigh power in stance
_FRONT_THIGH_DRIVE_MAX_POWER = 150.0  # W per leg, both signs
_FRONT_WHEELS = (0, 1)  # FL, FR in LEG_ORDER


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
    # Same sensor, contact threshold, gate and fade margin as Phase 3's
    # ``stance_retraction``.
    retraction = cfg.rewards["stance_retraction"].params
    cfg.rewards["front_thigh_drive"] = RewardTermCfg(
        func=xr.stance_thigh_power,
        weight=_FRONT_THIGH_DRIVE_WEIGHT,
        params={
            **{k: v for k, v in retraction.items() if k != "site_cfg"},
            "joint_cfg": SceneEntityCfg(
                "robot",
                joint_names=tuple(f"{leg}_thigh_joint" for leg in LEG_ORDER),
                preserve_order=True,
            ),
            "wheels": _FRONT_WHEELS,
            "max_power": _FRONT_THIGH_DRIVE_MAX_POWER,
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
