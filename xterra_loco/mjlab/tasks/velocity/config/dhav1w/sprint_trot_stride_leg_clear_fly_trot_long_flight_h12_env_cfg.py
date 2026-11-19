"""SprintTrotStrideLegClearFlyTrotLongFlight: FlyTrot with the flight reward
paying long flights only.

Why: FlyTrot (2026-11-19_06-22-00) learned to farm ``sprint_flight_time_to``
with one-step hops. Its gait probe (flat, 0 kg, cmd 5.5 / 6.0 / 6.5 m/s) at
model_36400 vs LegClear model_35900:

- flights per second 3.5 / 4.5 / 4.7 (35900: 2.1 / 2.9 / 3.3),
- flight p50 still one 20 ms policy step (p90 40 ms; TO 0.16 s),
- stride period unchanged at 0.28 s (TO 0.52 s), vx no higher.

``sprint_flight_time_to`` pays ``duration / T_fl*`` per flight, i.e. the same
per second of flight however it is split, so more short hops paid as much as
the longer flights the TO gait needs, and are far easier to find.

Change: ``sprint_flight_time_to`` uses :func:`xr.sprint_flight_time_long_to`
(same params and weight, plus ``MIN_FLIGHT`` and ``MAX_RATIO``):
``clamp((duration - MIN_FLIGHT) / (T_fl* - MIN_FLIGHT), 0, 1)`` per flight.

- a one-step hop (20 ms) earns 0, a two-step flight (40 ms) ~0.08, three
  steps ~0.23, the TO flight 1; pay per second of flight grows with the
  duration, so only lengthening the flight pays.
- a "flight" longer than ``MAX_RATIO x T_fl*`` earns 0: the 15 kg probes see
  rare 0.3-0.5 s all-wheels-up runs that no gait can fly (a contact the wheel
  sensor misses), which the old term paid in full.

The term keeps its name so the logs compare with FlyTrot. Everything else is
FlyTrot (``moe_fly_trot_explore_rl_cfg.py`` exploration included), so it
resumes the same checkpoints.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

from .sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg import dhav1w_sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg

MIN_FLIGHT = 0.03  # [s] between one (0.02) and two (0.04) policy steps
MAX_RATIO = 2.0


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_long_flight_h12_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg(play=play)
    fl = cfg.rewards["sprint_flight_time_to"]
    assert fl.func is xr.sprint_flight_time_to, fl.func
    fl.func = xr.sprint_flight_time_long_to
    fl.params = {**fl.params, "min_flight": MIN_FLIGHT, "max_ratio": MAX_RATIO}
    return cfg
