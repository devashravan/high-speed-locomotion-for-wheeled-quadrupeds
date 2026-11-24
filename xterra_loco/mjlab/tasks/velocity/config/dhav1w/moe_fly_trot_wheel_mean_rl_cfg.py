"""MoE H12 runner cfg that keeps the wheel actor mean inside the executable range.

On top of :func:`.moe_fly_trot_scratch_settle_rl_cfg.dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg`
(same network, same staged std caps and entropy schedule, so a Settle checkpoint resumes strictly and the
schedule carries on mid-ramp from the state saved in it).

Why. In the Tile40PrivLat12AbsCapsSettle run's models (4400 / 5400) the raw wheel action is 13-15 while the wheel
target clip is +-9 in action units (45 rad/s / the 5 rad/s action scale), so the executed target is on the clip on
96-99 % of the steps in the 114-case sweep and the wheel torque is saturated on 87-100 %. Everything above 9 executes
the same target, so the reward gives no signal about it and nothing lowers the mean
(:mod:`xterra_loco.mjlab.rl.moe_wheel_mean_ppo`). Here the mean gets a squared-hinge penalty beyond +-9.

``WHEEL_MEAN_COEF`` is PROVISIONAL: it is the weight of a term that is zero inside the range, chosen so that the
wheel term is of the order of the other actor-loss terms at the observed excess of ~5 (the hinge is ~25 there). The
runs log ``Loss/moe/wheel_mean_grad_norm`` (the gradient of the unweighted term on the actor, first minibatch of
each update) next to the actor's ``max_grad_norm`` (1.0), so a short smoke run calibrates it: the coefficient is
right when ``coef * wheel_mean_grad_norm`` is a fraction of 1.0 (the whole actor gradient is clipped to that norm)
and ``Loss/moe/wheel_mean_excess`` falls to ~0 within a few hundred iterations without ``Train/mean_reward`` or the
flat speed falling. Raise it if the excess does not fall, lower it if it takes the reward down.

Algorithm settings only: ``--resume`` keeps weights, optimizer and curricula.
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_ACTION_SCALE, DHAV1W_WHEEL_VEL_LIMIT
from xterra_loco.mjlab.rl.config import MoeStdSchedulePpoCfg, MoeWheelMeanPpoCfg

from .moe_fly_trot_scratch_settle_rl_cfg import dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg

# Executable range of the raw wheel action: the target clip over the action scale (= 9).
WHEEL_MEAN_LIMIT = DHAV1W_WHEEL_VEL_LIMIT / DHAV1W_WHEEL_ACTION_SCALE[".*_wheel_joint"]
WHEEL_MEAN_COEF = 0.05  # PROVISIONAL, see the module docstring
# The first smoke resume of model_4400 had a first-update KL of 1.08-1.11 at LR 1e-5 with the term's gradient norm at
# 146 (x 0.05 = 7.3 vs the actor's clip 1.0); from the second update on it was ~3 and the KL 0.012-0.014. The
# coefficient ramps from 0 over the first 100 updates of the run so the first steps are not taken on the term.
WHEEL_MEAN_WARMUP_ITERS = 100


def dhav1w_moe_fly_trot_wheel_mean_ppo_runner_cfg(**moe_kwargs) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_moe_fly_trot_scratch_settle_ppo_runner_cfg(**moe_kwargs)  # already a deep copy
    alg = cfg.algorithm
    assert isinstance(alg, MoeStdSchedulePpoCfg) and alg.std_stages, "builds on the staged-std algorithm"
    fields = {f.name: getattr(alg, f.name) for f in dataclasses.fields(alg) if f.name != "class_name"}
    cfg.algorithm = MoeWheelMeanPpoCfg(
        **fields, wheel_mean_coef=WHEEL_MEAN_COEF, wheel_mean_limit=WHEEL_MEAN_LIMIT,
        wheel_mean_warmup_iters=WHEEL_MEAN_WARMUP_ITERS,
    )
    return cfg
