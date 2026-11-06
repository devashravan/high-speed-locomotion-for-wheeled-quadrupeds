"""dhav1w ``highspeed_stride3_hist`` env: ``highspeed_stride3`` + a 16-frame actor
history + ground and motor randomisation.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStride3Hist-Dhav1w-Phase3``.
Builds on :func:`.highspeed_stride3_env_cfg.dhav1w_highspeed_stride3_env_cfg`.

ARCHITECTURE CHANGE (actor input 360 -> 960, estimator input 324 -> 864): the
deploy contract allows the history length to change, not the term order or
layout (README section 8). A ``highspeed_stride3`` checkpoint cannot be loaded
as is; extend it first with ``scripts/mjlab/extend_history.py`` (copies the
trained first-layer columns onto the newest 6 frames and zeroes the 10 older
ones, so the extended network starts as the exact same policy), then
``--warm_start`` from the extended file. Commit the code together with the
checkpoint it trains (README section 1).

H1. Actor history 6 -> 16 frames (0.12 -> 0.32 s, more than one 3.7 Hz stride):
    contact phase, slip and terrain have to be inferred from proprioception.
    FLORES (13 frames) and AER (30) use similar windows for periodic gaits.
H2. Ground softness for grass / turf (the real run is on "an open ground like
    a football field"): wheel-contact solref time constant U(0.02, 0.04) s and
    rolling friction U(0.005, 0.02) m per episode (``wheel_contact_softness``;
    the wheel geoms have ``priority="1"``, so theirs are the contact's).
H3. Motor strength: stall torque and torque cap x U(0.9, 1.1) per joint per
    episode (``motor_strength_scale``), as the proxy's Monte-Carlo worlds do.
    Gains and no-load speeds are untouched (deploy contract).
H4. More rough ground: flat 0.40 -> 0.30, random_rough 0.15 -> 0.25.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as xdr

from .highspeed_stride3_env_cfg import dhav1w_highspeed_stride3_env_cfg
from .new_env_cfg import _LEGS

ACTOR_HISTORY = 16                         # H1
_TIMECONST_RANGE = (0.02, 0.04)            # H2 [s]
_ROLLING_RANGE = (0.005, 0.02)             # H2 [m]
_MOTOR_SCALE_RANGE = (0.9, 1.1)            # H3
_TERRAIN_PROPORTIONS = {"flat": 0.30, "random_rough": 0.25}   # H4 (others unchanged)
_WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in _LEGS)


def dhav1w_highspeed_stride3_hist_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride3`` + 16-frame actor history + ground / motor DR."""
    cfg = dhav1w_highspeed_stride3_env_cfg(play=play)

    # ================= H1: longer actor history =================
    cfg.observations["actor"].history_length = ACTOR_HISTORY

    if play:
        return cfg

    # ================= H2, H3: ground and motor randomisation =================
    cfg.events["wheel_contact_softness"] = EventTermCfg(
        func=xdr.wheel_contact_softness, mode="reset",
        params={"timeconst_range": _TIMECONST_RANGE, "rolling_range": _ROLLING_RANGE,
                "asset_cfg": SceneEntityCfg("robot", geom_names=_WHEEL_GEOMS)},
    )
    cfg.events["motor_strength"] = EventTermCfg(
        func=xdr.motor_strength_scale, mode="reset",
        params={"scale_range": _MOTOR_SCALE_RANGE, "asset_cfg": SceneEntityCfg("robot")},
    )

    # ================= H4: more rough ground =================
    gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain is not None else None
    if gen is not None:
        for name, p in _TERRAIN_PROPORTIONS.items():
            gen.sub_terrains[name].proportion = p
        total = sum(t.proportion for t in gen.sub_terrains.values())
        assert abs(total - 1.0) < 1e-6, total

    return cfg
