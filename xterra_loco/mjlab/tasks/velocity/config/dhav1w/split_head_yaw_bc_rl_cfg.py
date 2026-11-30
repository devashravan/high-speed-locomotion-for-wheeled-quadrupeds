"""RL config for the DHAV-1W split-head actor, Phase 4a: the yaw drift fix.

Builds on :func:`.split_head_rl_cfg.dhav1w_split_head_unlocked_warm_ppo_runner_cfg`
(Phase 4's: entropy 0, std cap 0.35, the donor's wheel std kept) and swaps
the algorithm for ``YawBcSplitHeadPpoCfg`` (``rl/yaw_bc_ppo.py``): pure
behaviour cloning toward the warm-start donor fed a yaw-corrected command, the
student driving, no PPO step (``bc_only``; the estimator still trains). Same
network, so the deploy contract and the JIT export are unchanged.

Teacher (``rl/yaw_teacher.py``, ``uniform``): one correction for all 20
frames of the yaw command, from the gyro yaw rate averaged over the newest 3
frames, gain 2, cap 0.4 rad/s. Picked in plain-MuJoCo evals of Phase 4 run
2026-11-30_15-51-57 model_1000 (uniform, window 3, gain 1-10, cap 0.2-0.6).
Heading change over 13 s on pure vx (1, 3, 5) and vy (+-0.5, 1) commands with
encoder bias, obs noise, a 3 cm COM shift and 0-20 ms latency: mean 8.1 ->
4.3 deg, worst 28 -> 16.4; without the obs noise 8.4 -> 2.7, worst 22 -> 8.0.
Top speed at a 6 m/s command 5.26 -> 5.20 m/s (gain 6: 4.80, the noisy
3-frame correction jitters the wheels into saturation). Blocks after a run-up:
10 cm 1/12 falls (model_1000 2/12), 15 cm 16/36 (19/36). Small yaw commands
overshoot less (at 5 m/s 120-152 % -> 106-121 %).

Why the 3-frame window: the wheel head reads the newest 3 frames and the
wheel feed-forward averages the yaw command over all 20, so the first Phase 4a
teacher (each frame corrected from its own 20-frame gyro mean) shifted the
feed-forward by an amount the student cannot see. Run 2026-11-30_19-08-12 sat
at its starting gap (``bc/mse`` = ``bc/gap``, mostly the wheels) and model_150
drifted as model_1000. On synthetic data with per-frame gyro noise and pure BC,
the old teacher stalled at 0.73 of its gap after 60 updates, this one reached
0.15 (wheels 0.11).

Why no PPO: in that run PPO stepped at ~5e-4 over 40 minibatches against BC's
1e-4, the reverse of the team's p1 (copying weighted 100 against PPO). The
teacher is the donor wherever the gate is off, so those rows anchor the old
behaviour.

BC: rate 1e-4, target blended in over 30 updates, 150 iterations saved
every 25.
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import YawBcSplitHeadPpoCfg

from .split_head_rl_cfg import dhav1w_split_head_unlocked_warm_ppo_runner_cfg

_YAW_BC_GAIN = 2.0
_YAW_BC_WINDOW = 3  # newest frames: the wheel head's history
_YAW_BC_MAX_CORR = 0.4  # rad/s
_YAW_BC_UNIFORM = True
_BC_ONLY = True
_BC_LEARNING_RATE = 1.0e-4
_BC_BLEND_UPDATES = 30
_MAX_ITERATIONS = 150
_SAVE_INTERVAL = 25


def dhav1w_split_head_yaw_bc_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Phase 4a runner cfg: pure BC toward the yaw-corrected donor, no PPO step."""
    cfg = dhav1w_split_head_unlocked_warm_ppo_runner_cfg()
    algo = {f.name: getattr(cfg.algorithm, f.name) for f in dataclasses.fields(cfg.algorithm) if f.name != "class_name"}
    cfg.algorithm = YawBcSplitHeadPpoCfg(
        **algo,
        yaw_bc_gain=_YAW_BC_GAIN,
        yaw_bc_window=_YAW_BC_WINDOW,
        yaw_bc_max_corr=_YAW_BC_MAX_CORR,
        yaw_bc_uniform=_YAW_BC_UNIFORM,
        bc_only=_BC_ONLY,
        bc_learning_rate=_BC_LEARNING_RATE,
        bc_blend_updates=_BC_BLEND_UPDATES,
    )
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.save_interval = _SAVE_INTERVAL
    return cfg
