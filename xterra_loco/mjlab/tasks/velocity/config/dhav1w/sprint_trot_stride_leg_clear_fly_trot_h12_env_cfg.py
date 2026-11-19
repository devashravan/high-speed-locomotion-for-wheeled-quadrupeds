"""SprintTrotStrideLegClearFlyTrot: ToGait (the trajectory optimisation's
flying trot as reward targets) with the terms that still charged a flight
switched off at sprint speed, the gait targets on every sprint terrain and
paid twice as much. Resumes LegClear model_35900, as ToGait did, so the two
runs differ only by these changes (plus the exploration in
``moe_fly_trot_explore_rl_cfg.py``).

Why ToGait (2026-11-18_21-56-06, 1000 iterations from 35900) did not move:

- the gait stayed put: period 0.26 -> 0.28 s (TO 0.52 s at 6 m/s), flight one
  20 ms step (TO 0.16 s), its gait terms paid ~10 % of what the TO gait would
  (period 0.11, flight 0.21, knee 0.33 /s at 6 m/s vs ~1.9 /s each at the
  optimum), and ``Policy/mean_std`` sat at 0.25 the whole run (leg dims
  0.23-0.28, cap 0.30): little exploration around a 36k-iteration gait.
- three terms still charged flight on flat sprints: ``wheel_air_dwell``
  (each wheel up > 50 ms, relaxed only 0.5 at speed; a TO swing is 0.42 s),
  ``lin_vel_z`` (0.5 at speed; a 0.16 s flight leaves and lands at ~0.8 m/s
  vertical) and ``wheel_contact_cycles``. Near 35900's gait the step toward a
  longer flight paid about as much (+0.2 /s per extra 20 ms of flight) as
  these charged for it.
- the targets were on the flat column only (~30 % of the envs, fewer at a
  sprint command).

Changes, all at a sprint command (vx 4.5 -> 5.5 m/s, the TO terms' gate) on
``FLY_TERRAINS``. Blocks and drop are left out; their speed caps (3.0 / 3.75
m/s at 36899) never reach the gate anyway, and the TO is flat-ground only.

1. Flight no longer charged: ``wheel_air_dwell`` and ``wheel_contact_cycles``
   off (``speed_terrain_relaxed``), ``lin_vel_z`` faded the rest of the way to
   0 (``speed_relaxed_two_stage``, all terrains: sprints exist only on these).
2. The ToGait gait terms and its relaxations (``flight_penalty`` and
   ``stride_frequency`` off, flight steps in ``diagonal_swing``) on every
   ``FLY_TERRAINS`` column instead of flat only.
3. Gait pay doubled: ``sprint_flight_time_to`` 0.5 -> ``FLIGHT_WEIGHT``,
   ``sprint_stride_period_to`` 0.25 -> ``PERIOD_WEIGHT`` (~3.8 /s each at the
   unloaded optimum, below the ~9 /s of speed pay so speed still leads).

Not changed: the TO targets themselves, the stance-knee term, the hardware
terms (calf end stop at LegClear's -10; the TO's rear stance calf, -1.5 rad
at 6 m/s, is far from the -0.86 rad stop, so a flying trot should clear it on
its own), and everything outside the sprint gate.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_gait_h12_env_cfg import SPRINT_V
from .sprint_trot_stride_leg_clear_to_gait_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_to_gait_h12_env_cfg

FLY_TERRAINS = ("flat", "random_rough", "obstacles", "uneven")
FLIGHT_WEIGHT = 1.0  # ToGait 0.5
PERIOD_WEIGHT = 0.5  # ToGait 0.25
# terms whose ``_terrains`` / ``terrains`` / ``flight_terrains`` ToGait set to flat only
_TERRAIN_KEYS = {
    "flight_penalty": "_terrains",
    "stride_frequency": "_terrains",
    "diagonal_swing": "flight_terrains",
    "sprint_stride_period_to": "terrains",
    "sprint_flight_time_to": "terrains",
    "sprint_stance_knee_to": "terrains",
}


def _relax_at_sprint(term) -> None:
    """Wrap ``term`` so it is off at a sprint command on ``FLY_TERRAINS``."""
    term.params = {"_inner": f"{term.func.__module__}.{term.func.__name__}", "_cmd": "twist", "_v0": SPRINT_V[0],
                   "_v1": SPRINT_V[1], "_relax": 1.0, "_terrains": FLY_TERRAINS, **term.params}
    term.func = xr.speed_terrain_relaxed


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """ToGait with flight uncharged at sprint speed, its gait terms on every
    sprint terrain and paid twice as much."""
    cfg = dhav1w_sprint_trot_stride_leg_clear_to_gait_h12_env_cfg(play=play)
    R = cfg.rewards

    # 1. flight no longer charged at sprint speed
    for name in ("wheel_air_dwell", "wheel_contact_cycles"):
        _relax_at_sprint(R[name])
    lz = R["lin_vel_z"]
    assert lz.func is xr.speed_relaxed, lz.func
    lz.params = {**lz.params, "_v2": SPRINT_V[0], "_v3": SPRINT_V[1], "_relax2": 1.0 - lz.params["_relax"]}
    lz.func = xr.speed_relaxed_two_stage

    # 2. the gait terms on every sprint terrain
    for name, key in _TERRAIN_KEYS.items():
        R[name].params = {**R[name].params, key: FLY_TERRAINS}

    # 3. gait pay doubled
    R["sprint_flight_time_to"].weight = FLIGHT_WEIGHT
    R["sprint_stride_period_to"].weight = PERIOD_WEIGHT
    return cfg
