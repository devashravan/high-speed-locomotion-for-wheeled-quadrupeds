"""SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15: RsiStableFastNoRef
with the actuator latency held at 5 / 10 / 15 ms instead of a 20 -> 35 ms ramp.

Why (2026-11-23): the NoRef run (2026-11-23_04-17-34, from model_36899)
slowed as its latency ceiling rose. Over 1000 iterations the flat speed cap
went 5.9 -> 5.6 -> 5.3 -> 5.1 -> 5.0 while the ceiling went 20 -> 24 -> 28 ->
31 -> 35 ms. The speed held at the cap fell ~4.9 -> ~4.4 m/s, the fast
expert's share 0.16 -> 0.05, and the obstacle / rough / uneven caps
4.8-5.1 -> 4.0-4.25. model_36899 was trained with 5-20 ms on the legs only,
resampled every physics step. The user's call: keep the latency at most 15 ms
for now and vary it over 5, 10, 15 ms only.

Change vs RsiStableFastNoRef: ``events["actuator_latency"]`` draws one lag per
episode from U{``LAG_MIN`` .. ``LAG_MAX``} physics steps (5 ms each), on every
actuator group, wheels included, as before. ``curriculum["latency_levels"]`` is
removed, so the ceiling stays at ``LAG_MAX``. Speed-exam envs still get
``LAG_MIN``.

Actor observations, actions, network and deploy contract unchanged.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg import (
    dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg,
)

LAG_MIN = 1  # 5 ms
LAG_MAX = 3  # 15 ms


def dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_h12_env_cfg(
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_h12_env_cfg(play=play)
    if "actuator_latency" in cfg.events:
        params = cfg.events["actuator_latency"].params
        params["min_lag"], params["default_max_lag"] = LAG_MIN, LAG_MAX
    cfg.curriculum.pop("latency_levels", None)
    return cfg
