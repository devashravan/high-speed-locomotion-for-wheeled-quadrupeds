"""RL configs for the DHAV-1W Mixture-of-Experts study (He et al., Front. Robot. AI 2026).

Builds on :func:`.rl_cfg.dhav1w_phase1_ppo_runner_cfg`. Every run of the study
(MOE_PHASE0_AUDIT.md section 8) uses the same env (``dhav1w_new_env_cfg``), critic,
PPO constants, rollout length, action std cap and ``clip_actions``; only the
actor (and, for the MoE rows, the algorithm's load-balancing term) differs:

* M0   single MLP [512, 256, 128]        (``dhav1w_moe_baseline_ppo_runner_cfg``)
* M0L  single MLP [768, 384, 192]        capacity control (the paper's "large PPO")
* M1   MoE, N = 2, dense soft gating
* M2   MoE, N = 2, top-1, c_moe = 0
* M3   MoE, N = 2, top-1, c_moe = 0.01   paper method (gate trained by L_aux only)
* M3b  M3 with the straight-through gate
* M4   M3b with N = 3

With the concurrent velocity estimator (``velocity_estimator.py``, as in the
VelocityEstimator task), on ``dhav1w_velocity_estimator_new_env_cfg``:

* M0Est   single MLP + estimator     (``dhav1w_moe_estimator_baseline_ppo_runner_cfg``)
* M3Est   M3 + estimator; v_hat feeds the gate and every expert
* M3bEst  M3b + estimator

Each expert is the stock actor MLP [512, 256, 128]; the gate is the paper's
[128, 64]. The MoE actor is an architecture change: train from scratch, and
submit the ``model_<N>_jit.pt`` file (README section 1, CLAUDE.md 4.2.2).
"""

import copy
import os

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import MoeActorCfg, MoePpoCfg
from xterra_loco.mjlab.rl.runner import XTerraMoeRunner

from .rl_cfg import _assert_dhav1w_deploy_contract, dhav1w_phase1_ppo_runner_cfg
from .velocity_estimator_rl_cfg import dhav1w_velocity_estimator_ppo_runner_cfg

MOE_EXPERIMENT_NAME = "mjlab/dhav1w_moe_hybrid"

# Wheel slots of the interleaved [3 leg position, 1 wheel velocity] x 4 action.
WHEEL_ACTION_IDS = (3, 7, 11, 15)
# |vx_cmd| band edges (m/s) for the routing log: walk/turn, cruise, upper
# rolling, and above ~3.44 m/s where rolling alone runs out (CLAUDE.md, README).
SPEED_BAND_EDGES = (1.0, 2.5, 3.44)
# Newest commanded vx in the term-major actor vector: "command" is the first
# term (3 per frame), frames oldest -> newest; the history length comes from the
# same env var as env_cfgs.py's actor group. Checked against the built env by
# XTerraMoeRunner at startup.
SPEED_OBS_INDEX = (int(os.environ.get("XT_ACTOR_HISTORY_LEN", 6)) - 1) * 3
# The runner writes model_<N>_jit.pt next to model_<N>.pt; only digits before
# ".pt" may be picked by --resume (as in velocity_estimator_rl_cfg.py).
RESUME_CHECKPOINT_PATTERN = r"model_\d+\.pt"


class Dhav1wMoeRunner(XTerraMoeRunner):
    """MoE runner that asserts the dhav1w deploy contract at startup."""

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        _assert_dhav1w_deploy_contract(env)
        super().__init__(env, train_cfg, log_dir, device, **kwargs)


def dhav1w_moe_baseline_ppo_runner_cfg(
    hidden_dims: tuple[int, ...] = (512, 256, 128),
) -> RslRlOnPolicyRunnerCfg:
    """Single-MLP baseline of the study (M0, or M0L with wider layers)."""
    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())
    cfg.actor.hidden_dims = tuple(hidden_dims)
    cfg.experiment_name = MOE_EXPERIMENT_NAME
    return cfg


def dhav1w_moe_ppo_runner_cfg(
    routing: str = "sparse",
    num_experts: int = 2,
    top_k: int = 1,
    aux_coef: float = 0.01,
    estimator: bool = False,
) -> RslRlOnPolicyRunnerCfg:
    """MoE actor + MoePPO on top of the phase1 runner cfg.

    ``estimator=True`` adds the concurrent velocity estimator with the
    VelocityEstimator task's widths; the env must provide ``estimator_target``.
    """
    # Deep copy: the base cfg shares one critic and one algorithm object
    # across every config built from it.
    cfg = copy.deepcopy(dhav1w_phase1_ppo_runner_cfg())
    base_actor = cfg.actor
    cfg.actor = MoeActorCfg(
        hidden_dims=base_actor.hidden_dims,
        activation=base_actor.activation,
        obs_normalization=base_actor.obs_normalization,
        distribution_cfg=dict(base_actor.distribution_cfg),
        num_experts=num_experts,
        top_k=top_k,
        routing=routing,
        speed_obs_index=SPEED_OBS_INDEX,
        estimator_hidden_dims=_estimator_hidden_dims() if estimator else None,
    )
    base_alg = cfg.algorithm
    cfg.algorithm = MoePpoCfg(
        **{k: v for k, v in vars(base_alg).items() if k != "class_name"},
        moe_aux_coef=aux_coef,
        wheel_action_ids=WHEEL_ACTION_IDS,
        speed_band_edges=SPEED_BAND_EDGES,
    )
    cfg.load_checkpoint = RESUME_CHECKPOINT_PATTERN
    cfg.experiment_name = MOE_EXPERIMENT_NAME
    return cfg


def dhav1w_moe_estimator_baseline_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """Single-MLP + velocity-estimator baseline of the study (M0Est): the
    VelocityEstimator task's actor and algorithm, logged with the study."""
    cfg = copy.deepcopy(dhav1w_velocity_estimator_ppo_runner_cfg())
    cfg.experiment_name = MOE_EXPERIMENT_NAME
    return cfg


def _estimator_hidden_dims() -> tuple[int, ...]:
    """The VelocityEstimator task's estimator widths, so M0Est and the MoE rows match."""
    return tuple(dhav1w_velocity_estimator_ppo_runner_cfg().actor.estimator_hidden_dims)
