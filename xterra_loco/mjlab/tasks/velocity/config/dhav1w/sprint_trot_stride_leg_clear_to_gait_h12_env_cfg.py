"""SprintTrotStrideLegClearToGait: LegClearGait with its flat-sprint gait
levers replaced by the gait of the trajectory optimisation
(``scripts/sprint_feasibility_to.py``, results in ``analysis/feasibility/``,
report Part V K): a flying trot with long strides and long flights. Resumes
LegClear model_35900 (the fastest policy, the submission).

The optimisation (planar, one periodic flying-trot half-cycle, DC-motor
torque-speed curves, friction 0.8, effort-minimal at a fixed speed) finds,
with no payload, at 5.5 / 6.0 / 6.5 / 7.0 m/s: stride periods 0.58 / 0.52 /
0.48 / 0.45 s, flights of 0.155-0.162 s, duty 0.23 -> 0.14, stance calf front
-1.16 -> -1.37 rad and rear -1.39 -> -1.67 rad. With 15 kg on the trunk the
periods are 0.47 / 0.43 / 0.39 / 0.34 s, the flights 0.12-0.13 s and the stance
calves straighter (front -0.93 -> -1.07, rear -1.08 -> -1.12 rad).

``gait_to_probe.py`` on model_35900 (this task's sim, flat, straight, mean
actions; runs/gait_to_probe_35900.txt): it strides at ~0.26 s with
almost no flight (all four wheels up for ~0.02 s), front stance calf ~-1.50
and rear ~-1.19 rad. So it strides about twice as often as the optimum and
barely flies, with the front knees bent ~0.3 rad past the optimum and the
rear ones straighter than the unloaded optimum.

Changes (all on the flat column, commanded vx 4.5 -> 5.5 m/s, as LegClearGait):

1. Stride period toward the optimum: ``stride_frequency`` (pays strides
   SHORTER than 0.32 -> 0.21 s on every terrain) is turned off on flat sprints,
   and LegClearGait's ``stride_frequency_sprint`` (0.28 -> 0.22 s) is removed.
   ``sprint_stride_period_to`` pays periods from ``REF_PERIOD`` (35900's own)
   up to the optimised period for the env's commanded speed and payload; per
   stride, so its pay rate peaks at that period.
2. Flight as long as the optimum's: ``sprint_flight_time_to`` pays each
   all-four-up flight ``min(duration / T_fl*, 1)``. ``flight_penalty`` stays off
   on flat sprints (LegClearGait); ``diagonal_swing`` now also pays the flight
   steps there, which it scored 0 (a flying trot is diagonal stance + flight).
   ``non_diagonal_lift`` still charges bounds and paces.
3. Stance knees at the optimum's: ``sprint_stance_knee_to`` replaces
   LegClearGait's ``sprint_stance_knee`` (one -1.2 rad target for all legs,
   which pushes unloaded rear knees the wrong way: the optimum is -1.5 at
   6 m/s), with per-pair targets by speed and payload, capped at -1.2 rad
   (``CALF_TARGET_MAX``: the rear calves already pass the straight hard stop at
   push-off in the evaluator); std 0.4 for a gradient from 35900's front
   knees (~0.3 rad off).
4. ``sprint_swing_fold`` removed: its -1.6 rad swing limit is not in the
   optimum, which folds the swing calf to -1.9..-2.0 rad unloaded (-1.56..-1.67
   with 15 kg) to swing the leg forward.

Targets are looked up by commanded vx (clamped to 5.0-7.0 m/s) and the env's
payload (0-15 kg, privileged; rewards only), from the torque-100 % solutions:
the training's flat-sprint torque limit is 0.97, and the 90 % solutions differ
by <= 0.02 s and <= 0.05 rad.

Kept from LegClearGait: flat sprints pushed with the row, no headroom, the
command's 3 m/s^2 sideways limit, ``flight_penalty`` off on flat sprints, and
everything below it. Only rewards change, so model_35900 resumes as is.

Limits of the targets: the optimisation is planar (no roll, yaw or lateral
balance), one ideal cycle, no actuator delay or PD tracking. The terms pay
progress TOWARD its gait, capped there, rather than charging the distance.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .env_cfgs import AXLE_SITES
from .sprint_trot_stride_leg_clear_gait_h12_env_cfg import (
    SPRINT_TERRAINS,
    SPRINT_V,
    dhav1w_sprint_trot_stride_leg_clear_gait_h12_env_cfg,
)

# ---- optimised gait (analysis/feasibility/trot_v<v>_p<kg>_t1.json): rows
# 0 kg / 15 kg payload, columns commanded vx 5.0 / 5.5 / 6.0 / 6.5 / 7.0 m/s
V_GRID = (5.0, 5.5, 6.0, 6.5, 7.0)  # [m/s]
KG_GRID = (0.0, 15.0)  # [kg]
PERIOD_GRID = ((0.677, 0.580, 0.523, 0.483, 0.446), (0.531, 0.466, 0.425, 0.386, 0.342))  # [s]
FLIGHT_GRID = ((0.152, 0.155, 0.160, 0.162, 0.160), (0.126, 0.131, 0.132, 0.127, 0.117))  # [s]
# stance calf: mean of the solution's touchdown and liftoff angles [rad]
TO_CALF_FRONT_GRID = ((-1.10, -1.16, -1.20, -1.29, -1.37), (-0.90, -0.93, -0.94, -1.00, -1.07))
TO_CALF_REAR_GRID = ((-1.24, -1.39, -1.51, -1.57, -1.67), (-0.95, -1.08, -1.16, -1.16, -1.12))
# ... capped at -1.2 rad: the calf's straight hard stop is -0.86 rad, and in the
# evaluator (sim2sim, flat, 5.5 / 6.0 m/s) model_35900's rear calves, at a stance
# median of -1.21, already extend to -0.786 at push-off: 74 mrad past the stop
# (FAIL "joint-limit margin"). A straighter stance than -1.2 moves push-off
# further into it; the loaded optimum ran against the stop as a constraint.
CALF_TARGET_MAX = -1.2  # [rad]
CALF_FRONT_GRID = tuple(tuple(min(q, CALF_TARGET_MAX) for q in row) for row in TO_CALF_FRONT_GRID)
CALF_REAR_GRID = tuple(tuple(min(q, CALF_TARGET_MAX) for q in row) for row in TO_CALF_REAR_GRID)
_TO = {"command_name": "twist", "v_grid": V_GRID, "kg_grid": KG_GRID, "v0": SPRINT_V[0], "v1": SPRINT_V[1],
       "terrains": SPRINT_TERRAINS, "payload_event": "payload"}

# ---- 1. stride period
REF_PERIOD = 0.26  # [s] model_35900's median period on flat sprints (gait_to_probe.py)
PERIOD_MIN_STROKE = 0.15  # [m] the optimum sweeps (v - 3.87 m/s) x T_stance ~0.21 m
PERIOD_WEIGHT = 0.25  # at the optimum 4 / 0.52 strides/s -> ~1.9 /s (unloaded)
# ---- 2. flight
FLIGHT_WEIGHT = 0.5  # at the optimum 2 / 0.52 flights/s -> ~1.9 /s (unloaded)
# ---- 3. stance knee
KNEE_WEIGHT = 1.0  # as LegClearGait's sprint_stance_knee
KNEE_STD = 0.4  # [rad]

_CALF = SceneEntityCfg("robot", joint_names=(".*_calf_joint",))


def dhav1w_sprint_trot_stride_leg_clear_to_gait_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """LegClearGait with the flat-sprint gait terms aimed at the optimised
    flying trot: long strides, long flights, per-pair stance knees."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_gait_h12_env_cfg(play=play)
    R = cfg.rewards
    for name in ("sprint_stance_knee", "sprint_swing_fold", "stride_frequency_sprint"):
        R.pop(name)

    # 1. stride period: no pay for shorter strides on flat sprints, pay toward the optimum
    sf = R["stride_frequency"]
    sf.params = {"_inner": f"{sf.func.__module__}.{sf.func.__name__}", "_cmd": "twist", "_v0": SPRINT_V[0],
                 "_v1": SPRINT_V[1], "_relax": 1.0, "_terrains": SPRINT_TERRAINS, **sf.params}
    sf.func = xr.speed_terrain_relaxed
    R["sprint_stride_period_to"] = RewardTermCfg(
        func=xr.sprint_stride_period_to, weight=PERIOD_WEIGHT,
        params={**_TO, "sensor_name": "wheels_ground_contact",
                "site_cfg": SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True),
                "period_grid": PERIOD_GRID, "ref_period": REF_PERIOD, "min_stroke": PERIOD_MIN_STROKE},
    )
    # 2. flight
    R["sprint_flight_time_to"] = RewardTermCfg(
        func=xr.sprint_flight_time_to, weight=FLIGHT_WEIGHT,
        params={**_TO, "sensor_name": "wheels_ground_contact", "flight_grid": FLIGHT_GRID},
    )
    ds = R["diagonal_swing"]
    ds.params = {**ds.params, "flight_terrains": SPRINT_TERRAINS, "flight_v0": SPRINT_V[0], "flight_v1": SPRINT_V[1]}
    # 3. stance knees per pair
    R["sprint_stance_knee_to"] = RewardTermCfg(
        func=xr.sprint_stance_knee_to, weight=KNEE_WEIGHT,
        params={**_TO, "sensor_name": "wheels_ground_contact", "front_grid": CALF_FRONT_GRID,
                "rear_grid": CALF_REAR_GRID, "std": KNEE_STD, "asset_cfg": _CALF},
    )
    return cfg
