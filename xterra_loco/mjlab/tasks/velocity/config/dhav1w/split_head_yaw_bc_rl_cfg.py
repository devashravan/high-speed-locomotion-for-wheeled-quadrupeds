"""RL config for the DHAV-1W split-head actor, Phase 4a: the yaw drift fix.

Builds on :func:`.split_head_rl_cfg.dhav1w_split_head_unlocked_warm_ppo_runner_cfg`
(Phase 4's: entropy 0, std cap 0.35, the donor's wheel std kept) and swaps
the algorithm for ``YawBcSplitHeadPpoCfg`` (``rl/yaw_bc_ppo.py``): the same
PPO, plus behaviour cloning toward the warm-start donor fed a yaw-corrected
command. Same network, so the deploy contract and the JIT export are
unchanged.

Teacher (``rl/yaw_teacher.py``), picked in plain-MuJoCo evals of Phase 4 run
2026-11-30_15-51-57 model_1000 (gain 1-8, window 5-20 frames, cap 0.2-0.4):
gain 4, window 20 frames (0.4 s), cap 0.2 rad/s. Heading change over 13 s on
pure vx (1, 3, 5) and vy (+-0.5, 1) commands with encoder bias, obs noise, a
3 cm COM shift and 0-20 ms latency: mean 8.1 -> 3.9 deg, worst 28 -> 10.5 deg;
without the obs noise 8.4 -> 2.2 deg, worst 22 -> 5.3. Gains above 4 wander.
Blocks, top speed and turns (|wz| >= 0.3, gated off) unchanged; small yaw
commands overshoot less (at 5 m/s 120-152 % -> 106-126 %).

BC: rate 1e-4 (Phase 4's adaptive PPO rate sat around 4-8e-4), target
blended in over 30 updates, 300 iterations saved every 25. No actor freeze:
the env and rewards are Phase 4's, which the critic was trained on.
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import YawBcSplitHeadPpoCfg

from .split_head_rl_cfg import dhav1w_split_head_unlocked_warm_ppo_runner_cfg

_YAW_BC_GAIN = 4.0
_YAW_BC_WINDOW = 20  # frames, the whole actor history
_YAW_BC_MAX_CORR = 0.2  # rad/s
_BC_LEARNING_RATE = 1.0e-4
_BC_BLEND_UPDATES = 30
_MAX_ITERATIONS = 300
_SAVE_INTERVAL = 25


def dhav1w_split_head_yaw_bc_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Phase 4a runner cfg: Phase 4's PPO plus BC toward the yaw-corrected donor."""
    cfg = dhav1w_split_head_unlocked_warm_ppo_runner_cfg()
    algo = {f.name: getattr(cfg.algorithm, f.name) for f in dataclasses.fields(cfg.algorithm) if f.name != "class_name"}
    cfg.algorithm = YawBcSplitHeadPpoCfg(
        **algo,
        yaw_bc_gain=_YAW_BC_GAIN,
        yaw_bc_window=_YAW_BC_WINDOW,
        yaw_bc_max_corr=_YAW_BC_MAX_CORR,
        bc_learning_rate=_BC_LEARNING_RATE,
        bc_blend_updates=_BC_BLEND_UPDATES,
    )
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.save_interval = _SAVE_INTERVAL
    return cfg
