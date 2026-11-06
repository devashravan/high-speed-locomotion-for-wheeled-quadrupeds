"""dhav1w ``highspeed_stride_stability2`` env: ``highspeed_stride_stability`` with a
speed-proportional stall gate on the wheel-lift term and course-height blocks.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStrideStability2-Dhav1w-Phase3``,
for ``--warm_start`` from a ``highspeed_stride_stability`` checkpoint (~model_3000).
Same network, observations and actions; deploy contract unchanged. Builds on
:func:`.highspeed_stride_stability_env_cfg.dhav1w_highspeed_stride_stability_env_cfg`.

Why: in the ``highspeed_stride_stability`` run (iterations 0-2760)
``lift_limb_on_face`` averaged ~0.001 per episode and ``body_lift_when_stalled``
~0.0005, against ~0.75 for ``track_lin_vel_x``: under 0.1 % of the signal. The
stall gate ``clip(0.5 |cmd|, 0.10, 0.50)`` was V2-Mid's, trained near 1 m/s,
where the robot really does halt against a face. Here the obstacle columns run
at 2.5-3.0 m/s; at that speed the robot climbs over, steers around or falls,
and almost never drops below 0.5 m/s, so the term never fires. The climbing
seen so far (terrain mean 0 -> 7.6, block falls 14 % -> 6 %) came from the
curriculum and the progress terms. Separately, the course's blocks are
10-20 cm (``scripts/_course_builder.py``) while training stopped at 14 cm.

S1. ``lift_limb_on_face`` stall bar ``clip(0.5 |cmd|, 0.10, 1.5)``: the max
    0.50 -> 0.5 x 3.0 m/s obstacle-column cap = 1.5 m/s, so the gate is exactly
    "lost half the commanded speed" on every column where crossing is trained
    (curb_rings, blocks <= 3.0 m/s; stairs <= 2.0). Above 3.0 m/s only the
    heightfield obstacle / rough columns have faces; there the bar stays at
    1.5 m/s, so a robot still accelerating toward a fresh 6 m/s command, whose
    swinging wheel brushes a bump, is not paid for an ordinary stride. The
    face-contact gate (horizontal force > 10 N and > vertical) keeps it off flat
    ground. Weight 0.6 -> 1.0: still a rare event, so it needs more pull.
S2. ``body_lift_when_stalled`` unchanged (0.15 m/s absolute). It has no face
    gate: a relative bar would count every acceleration phase as "stalled" and
    pay for the trunk bobbing upward, i.e. hopping.
S3. ``curb_rings`` / ``blocks`` height 2-14 cm -> 2-20 cm, the course's block
    range (``HARD=1`` course goes to 25 cm; not targeted). The curriculum ramps
    height with the row, so row 0 stays a few centimetres.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .highspeed_stride_stability_env_cfg import (
    _LIFT_STALL_FRAC,
    _OBSTACLE_SPEED_CAP,
    dhav1w_highspeed_stride_stability_env_cfg,
)

_LIFT_WEIGHT = 1.0                                       # S1
_LIFT_STALL_MAX = _LIFT_STALL_FRAC * _OBSTACLE_SPEED_CAP  # S1 [m/s] = 1.5
_OBSTACLE_HEIGHT = (0.02, 0.20)                          # S3 [m]
_NEW_COLUMNS = ("curb_rings", "blocks")


def dhav1w_highspeed_stride_stability2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride_stability`` + speed-proportional wheel-lift gate, 20 cm blocks."""
    cfg = dhav1w_highspeed_stride_stability_env_cfg(play=play)

    # ================= S1: wheel lift at a face, stall bar scales with |cmd| =================
    lift = cfg.rewards["lift_limb_on_face"]
    lift.weight = _LIFT_WEIGHT
    lift.params = {**lift.params, "projected_velocity_max": _LIFT_STALL_MAX}

    # ================= S3: curb-ring / block height up to the course's 20 cm =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        for name in _NEW_COLUMNS:
            gen.sub_terrains[name].height_range = _OBSTACLE_HEIGHT

    return cfg
