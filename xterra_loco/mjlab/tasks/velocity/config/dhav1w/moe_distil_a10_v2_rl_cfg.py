"""A10 kickstarting, v2: the P4 algorithm with the corrections from P4's sweep (DISTIL_PROGRESS.md §7).

On top of :func:`.moe_distil_a10_rl_cfg.dhav1w_moe_distil_a10_ppo_runner_cfg` (same networks, experiment name and
schedule machinery, so ``--resume`` of ``model_10800`` works as for P4):

* ``bc_reduction="batch"``: both terms divide by the batch size. In P4 each term divided by its own active
  samples, so each of A10's 4.8 % of samples pulled on the shared weights ~10x harder than each retention sample
  (lambda_A 0.5 / 0.048 against lambda_B 1.0 / 0.95). Now lambda_A / lambda_B is the per-sample ratio.
* ``lambda_A`` 4 -> 1 over 1500 updates (per A sample: 4x, then 1x a retention sample; P4 was ~10x -> ~2x),
  100-update warm-up as P4. ``lambda_B`` held at 1 for the whole run: P4 annealed it to 0.1 by 1500 updates and
  ``loss_B`` (drift from model_10800 outside A10's region) rose 0.11 -> 0.16 as it did.
* A10's region narrowed: ``|vy|, |wz| <= 0.15`` (was 0.3), lag <= 3 physics steps (was 4). P4 doubled the yaw
  tracking error of model_10800 in every straight high-speed group (heading hold is small yaw commands, which were
  A10's to answer; A10's own yaw error is the worst of the three).
* Per-term dimension weights: A10's wheel speeds at half weight (the wheel differential steers; PPO's yaw terms
  and the shared weights keep more of model_10800's answer), the retention anchor's hips at 0.3 (the rear-hip
  posture reward has to move them; model_10800 runs them 0.12-0.16 rad inward).
* ``label_bounds_obs_group="label_bounds"``: both teachers' labels clamped to 85 % of the motor torque
  (:func:`...mdp.observations.label_torque_bounds`).
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import KickstartPpoCfg

from .moe_distil_a10_rl_cfg import TEACHER_PATH, dhav1w_moe_distil_a10_ppo_runner_cfg

V2_ALGORITHM = dict(
    bc_reduction="batch",
    a_coef_start=4.0,
    a_coef_end=1.0,
    a_anneal_iters=1500,
    b_coef_start=1.0,
    b_coef_end=1.0,
    b_hold_iters=3000,
    b_anneal_iters=3000,
    a_max_vy=0.15,
    a_max_wz=0.15,
    a_max_lag_steps=3,
    teacher_action_weights=tuple(0.5 if j == "wheel" else 1.0 for _ in range(4) for j in ("hip", "thigh", "calf", "wheel")),
    retention_action_weights=tuple(0.3 if j == "hip" else 1.0 for _ in range(4) for j in ("hip", "thigh", "calf", "wheel")),
    label_bounds_obs_group="label_bounds",
)


def dhav1w_moe_distil_a10_v2_ppo_runner_cfg(
    teacher_path: str | None = TEACHER_PATH, **moe_kwargs
) -> RslRlOnPolicyRunnerCfg:
    """``teacher_path=None``: retention-only (the A10 term off), the v2 env's own control."""
    cfg = dhav1w_moe_distil_a10_ppo_runner_cfg(teacher_path=teacher_path, **moe_kwargs)  # a deep copy
    assert type(cfg.algorithm) is KickstartPpoCfg, type(cfg.algorithm)
    cfg.algorithm = dataclasses.replace(cfg.algorithm, **V2_ALGORITHM)
    return cfg
