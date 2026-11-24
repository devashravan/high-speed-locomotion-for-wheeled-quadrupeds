"""MoE H12 runner cfg for settling the fly-trot scratch run's action noise in stages.

On top of :func:`.moe_fly_trot_scratch_explore_rl_cfg.dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg`.
Why (Tile40PrivLat1LowCaps run 2026-11-24_03-48-05, iterations 1204 -> 7667):
the stds only grew. ``Policy/mean_std`` 0.95 -> 1.7, the wheel stds sat on their
4.0 cap from iteration ~3000 (4.0 x the wheel scale 5 = 20 rad/s of wheel-speed
noise on a +-45 rad/s clip) and the leg stds at 0.8-1.0 (0.1-0.25 rad of
joint-target noise per step), entropy 27. The fall-over terminations rose from
0.75 to 3.9 between iterations 3450 and 3800 and the fleet speed exam failed
24-37 % of its windows; the sweep (model_3200 / 6000 / 7600) lost every terrain
case to self-collisions and falls. The MoE line that reached a 6.1 m/s cap and
105/114 trained at wheel 0.25 / leg 0.40 caps with entropy 0.002; the earlier
scratch line's Settle stage set 0.5 / 0.40 / 0.002.

A single cap that low would change the noise 8x (wheel) on the first update, so
the caps and the entropy coefficient come down in stages
(:mod:`xterra_loco.mjlab.rl.moe_std_schedule_ppo`): each stage ramps linearly
over ``STD_RAMP_ITERS`` updates and starts once the previous ramp is done and
either its iteration is reached or the batch's top speed (95th percentile of
the true |vx|, smoothed) reaches its speed:

    stage  start iter  or speed  wheel cap  leg cap  entropy_coef
      0       3200        -         2.5       0.80     0.006
      1       3800       5.0        1.5       0.60     0.004
      2       4400       5.3        1.0       0.50     0.003
      3       5000       5.6        0.5       0.40     0.002

The iterations are the run's own (the update count is saved in checkpoints):
stage 0 starts at the first update of a resume from ``model_3200``. Per update a
cap moves by at most 0.005 (wheel) and 0.0007 (leg). A resume from a later
checkpoint of this stage carries on mid-ramp. The caps only bind where the std
is above them: a std the gradient has already lowered is left alone.

Algorithm settings only: ``--resume`` keeps weights, optimizer and curricula.
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import MoeRoutePpoCfg, MoeStdSchedulePpoCfg

from .moe_fly_trot_scratch_explore_rl_cfg import dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg

# (start_iter, start_speed [m/s], wheel_cap, leg_cap, entropy_coef); the std starts the run at
# ~4.0 (wheel) and ~1.0 (leg) with entropy_coef 0.01
STD_STAGES = (
    (3200, 0.0, 2.5, 0.80, 0.006),
    (3800, 5.0, 1.5, 0.60, 0.004),
    (4400, 5.3, 1.0, 0.50, 0.003),
    (5000, 5.6, 0.5, 0.40, 0.002),
)
STD_RAMP_ITERS = 300


def dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_fly_trot_scratch_explore_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    alg = cfg.algorithm
    assert isinstance(alg, MoeRoutePpoCfg) and alg.project_std, "the caps act through project_std"
    assert alg.wheel_std_max is None and alg.leg_std_max is None
    fields = {f.name: getattr(alg, f.name) for f in dataclasses.fields(alg) if f.name != "class_name"}
    cfg.algorithm = MoeStdSchedulePpoCfg(**fields, std_stages=STD_STAGES, std_ramp_iters=STD_RAMP_ITERS)
    return cfg
