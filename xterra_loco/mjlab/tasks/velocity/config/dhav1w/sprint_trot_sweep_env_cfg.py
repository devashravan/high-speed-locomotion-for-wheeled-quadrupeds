"""SprintTrotLean with the leg-sweep reward paid up to 3.0 m/s instead of 2.0.

``stance_retraction`` pays ``clamp(v_base_x - v_axle_x, 0, max_rate)`` per
stance wheel: how much faster the body moves than the axles on the ground,
i.e. the leg's backward sweep. Evidence (sim2sim, flat, mean policy, stance =
contact force > 10 N, 4-10 s of each run):

* Body speed = wheel rolling + leg sweep. At a 6 m/s command model_30197 runs
  5.17 m/s, model_25699 5.38 m/s; both roll at ~3.1 m/s (~36 rad/s, the wheels
  sit on their torque curve 65-71 % of the time), so the 0.2 m/s gap is the
  sweep: median 1.86-2.07 m/s per leg against 1.98-2.41 m/s.
* At 5.5-6 m/s commands 22-95 % of model_30197's stance samples already sweep
  faster than 2.0 m/s, where the reward is clipped: no gradient toward a
  faster sweep.
* The sweep is the thigh's: 1.5-2.1 m/s of it from thigh rotation, -0.1 to
  +0.4 m/s from the knee. The thigh runs at 0.20-0.29 of its no-load speed in
  stance; its power peaks at half no-load (9.5 rad/s), a 3.47 m/s sweep with
  its 0.365 m lever. 3.0 stays below that point. The knee reaches 0.85 of its
  no-load speed almost only in swing (93-100 % of those samples).

Only a reward parameter changes (no observation, action or network change),
so a SprintTrotLean checkpoint resumes onto it.
"""

from mjlab.envs import ManagerBasedRlEnvCfg

from .sprint_trot_lean_env_cfg import dhav1w_sprint_trot_lean_env_cfg

SWEEP_MAX_RATE = 3.0  # [m/s] was 2.0


def dhav1w_sprint_trot_sweep_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """SprintTrotLean with ``stance_retraction`` clipped at SWEEP_MAX_RATE."""
    cfg = dhav1w_sprint_trot_lean_env_cfg(play=play)
    cfg.rewards["stance_retraction"].params["max_rate"] = SWEEP_MAX_RATE
    return cfg
