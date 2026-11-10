"""dhav1w ``highspeed_stride_stability3`` env: ``highspeed_stride_stability2`` with
obstacle crossing pushed above 3 m/s.

Registered as ``xTerra-Mjlab-Velocity-HighSpeedStrideStability3-Dhav1w-Phase3``,
for ``--warm_start`` from a ``highspeed_stride_stability2`` checkpoint
(``model_2500``). Same network, observations and actions; deploy contract
unchanged. Builds on
:func:`.highspeed_stride_stability2_env_cfg.dhav1w_highspeed_stride_stability2_env_cfg`.

Why: stability2 ``model_2500`` finishes the course (blocks 10-20 cm, stairs,
drop) at 2.5-4.0 m/s and runs 100 m in 21.3 s, but its curb-ring / block
columns never command more than 3.0 m/s. It is the obstacle expert of the
planned two-expert policy (speed expert: gait_sprint4, 17.8 s / 100 m but 0/3
course runs at 4.0 m/s, falling on the blocks). The experts must overlap where
the gate hands over (3-5 m/s), so this stage teaches the obstacle expert to
cross at speed.

T1. ``obstacle_speed_cap_from_levels`` (``mdp/obstacle_speed.py``): the
    curb-ring / block command cap starts at 3.0 m/s and rises by 0.25 m/s at
    most every 100 iterations while those columns' mean terrain level is
    >= 7 (~8.3 cm, the wheel radius), up to 4.5 m/s; it drops 0.25 m/s
    (not below 3.0) when the level falls below 5. A fixed 4.5 cap would put
    20 cm blocks at 4.5 m/s on the top rows from the first iteration, and a
    fall-rate gate would fight the terrain curriculum (which always pushes rows
    up until falls appear). Stairs stay at 2.0 m/s.
T2. ``lift_limb_on_face`` -> ``lift_limb_on_face_impact``: no 1.5 m/s ceiling
    on the stall bar. "Losing speed at a face" = face contact AND
    ``|cmd| - proj > 0.4 |cmd|`` AND filtered forward acceleration < 0.5 m/s^2
    (not speeding up). The acceleration test replaces the ceiling's job
    (ignoring the run-up after a fresh fast command), so at 4.5 m/s a hit
    that costs 1.8 m/s already pays, where the old bar needed a drop to
    1.5 m/s. Weight 1.0 as in stability2.
T3. Log-only ``face_contact`` / ``face_speed_deficit`` metrics: their ratio is
    the mean speed deficit at a face, to calibrate T2's 0.4 from data.

Everything else is stability2: terrain mix and heights (curb rings / blocks
2-20 cm), stairs 2.0 m/s, promotion bar 0.5 on those columns, body lift,
hip deviation, the fleet speed curriculum from 6.0 m/s, stride rewards and
dash lane.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg

from xterra_loco.mjlab.tasks.velocity.mdp import obstacle_speed as osp

from .highspeed_stride_stability2_env_cfg import dhav1w_highspeed_stride_stability2_env_cfg
from .highspeed_stride_stability_env_cfg import _NEW_COLUMNS, _OBSTACLE_SPEED_CAP

_CAP_MAX = 4.5          # T1 [m/s]
_CAP_STEP = 0.25        # T1 [m/s]
_LEVEL_UP = 7.0         # T1 (row of 20; ~8.3 cm on curb rings / blocks)
_LEVEL_DOWN = 5.0       # T1 (~6.5 cm)
_CAP_COOLDOWN = 2400    # T1 env steps (100 iterations)
_DEFICIT_FRAC = 0.4     # T2
_ACCEL_MAX = 0.5        # T2 [m/s^2]


def dhav1w_highspeed_stride_stability3_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """``highspeed_stride_stability2`` + level-gated obstacle speed cap and impact-gated lift."""
    cfg = dhav1w_highspeed_stride_stability2_env_cfg(play=play)

    # ================= T2: impact-gated wheel lift (replaces lift_limb_on_face) =================
    old = cfg.rewards["lift_limb_on_face"]
    cfg.rewards["lift_limb_on_face"] = RewardTermCfg(
        func=osp.lift_limb_on_face_impact,
        weight=old.weight,
        params={
            "sensor_name": old.params["sensor_name"],
            "asset_cfg": old.params["asset_cfg"],
            "command_name": old.params["command_name"],
            "deficit_frac": _DEFICIT_FRAC,
            "accel_max": _ACCEL_MAX,
        },
    )

    # ================= T3: face-contact calibration metrics (log only) =================
    cfg.metrics = dict(cfg.metrics)
    cfg.metrics.update(
        {
            "face_contact": MetricsTermCfg(func=osp.face_contact),
            "face_speed_deficit": MetricsTermCfg(func=osp.face_speed_deficit),
        }
    )

    # ================= T1: level-gated obstacle speed cap =================
    if not play:
        cfg.curriculum = dict(cfg.curriculum)
        cfg.curriculum["obstacle_speed"] = CurriculumTermCfg(
            func=osp.obstacle_speed_cap_from_levels,
            params={
                "command_name": "twist",
                "columns": _NEW_COLUMNS,
                "cap_start": _OBSTACLE_SPEED_CAP,
                "cap_max": _CAP_MAX,
                "step": _CAP_STEP,
                "level_up": _LEVEL_UP,
                "level_down": _LEVEL_DOWN,
                "cooldown_steps": _CAP_COOLDOWN,
            },
        )

    return cfg
