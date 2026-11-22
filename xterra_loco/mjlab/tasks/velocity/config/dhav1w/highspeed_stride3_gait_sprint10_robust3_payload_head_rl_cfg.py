"""Runner cfg for ``highspeed_stride3_gait_sprint10_robust3_payload_head`` (Run 1,
20 Nov; env: ``highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg.py``).

Robust3's runner cfg (``dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg``:
12-frame mirror velocity-estimator actor 512-256-128 ELU, CaT PPO with the
teacher anchor, std cap 0.4, entropy 0.002, lr 1e-4 fixed, seed 42) with:

* actor ``PayloadEstimatorMLPModel`` (``rl/payload_estimator.py``): the same
  estimator and policy MLP, the estimator's output 3 -> 6 (velocity + payload
  mass, COM x, COM y), the policy MLP's input 723 -> 726. ARCHITECTURE CHANGE:
  commit with the checkpoint it produces;
* algorithm ``AnchoredCaTPayloadEstimatorPPO`` (``rl/payload_estimator_ppo.py``):
  Robust3's, plus the estimator loss logged per part;
* 1000 iterations (Robust3 1000 is the donor and the submitted policy);
* own experiment folder.

Warm start: Robust3 ``model_1000`` converted by ``scripts/mjlab/add_payload_head.py``
(new input columns zero: the same policy at iteration 0; the anchor's teacher
is then Robust3 1000 itself).
"""

import dataclasses

from mjlab.rl import RslRlOnPolicyRunnerCfg

from xterra_loco.mjlab.rl.config import (
    AnchoredCaTPayloadEstimatorPpoCfg,
    AnchoredCaTVelocityEstimatorPpoCfg,
    PayloadEstimatorModelCfg,
    VelocityEstimatorModelCfg,
)

from .highspeed_stride3_gait_sprint10_robust_rl_cfg import dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg

_MAX_ITERATIONS = 1_000


def _fields(obj) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj) if f.name != "class_name"}


def dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg()
    assert type(cfg.actor) is VelocityEstimatorModelCfg, type(cfg.actor)
    assert type(cfg.algorithm) is AnchoredCaTVelocityEstimatorPpoCfg, type(cfg.algorithm)
    cfg.actor = PayloadEstimatorModelCfg(**_fields(cfg.actor))
    cfg.algorithm = AnchoredCaTPayloadEstimatorPpoCfg(**_fields(cfg.algorithm))
    cfg.max_iterations = _MAX_ITERATIONS
    cfg.experiment_name = "mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head"
    return cfg
