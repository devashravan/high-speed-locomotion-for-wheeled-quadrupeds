"""Phase16h runner config: baseline B1 p1_2159 network, warm-started from its checkpoint, on our 16g env.

* actor: ``MirrorCapEstimatorModel`` (``rl/phase16h_model.py``) = p1_2159's EstimatorMLPModel
  (512-256-128, estimator 256-128, no wheel feed-forward, no obs normalisation) + its mirror average
  + the 39.5 rad/s wheel cap; exported as p1_2159's TorchScript form with the cap.
* algorithm: ``AnchorPPO`` = EstimatorPPO + CaT soft terminations (as AdaptivePPO) + the teacher
  anchor to the frozen p1_2159 TorchScript (its gait), weight 1 -> 0.3 over 1500 updates; the actor is frozen
  for the first 50 updates while the critic learns 16h's returns (p1_2159's own run did the same).
* p1_2159's own PPO settings: learning rate 1e-5 (adaptive, KL 0.0075), entropy 0.001, std cap 0.4;
  its std (legs 0.15-0.23, wheels 0.36-0.40) kept, floored at 0.10 / 0.05.
* 3000 iterations, saved every 100: time to settle a new stride; pick the checkpoint by evaluation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16b_env_cfg import WHEEL_SCALE
from .phase16f_env_cfg import WHEEL_CAP_16F
from .phase16g_rl_cfg import Phase16gRunner, dhav1w_phase16g_runner_cfg
from .rl_cfg import EstimatorModelCfg, SymmetricEstimatorPpoAlgorithmCfg, _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase16hModelCfg(EstimatorModelCfg):
    mirror: bool = True
    wheel_cap: float = WHEEL_CAP_16F / WHEEL_SCALE
    class_name: str = "xterra_loco.mjlab.rl.phase16h_model:MirrorCapEstimatorModel"


@dataclass
class AnchorPpoAlgorithmCfg(SymmetricEstimatorPpoAlgorithmCfg):
    teacher_path: str = ""
    anchor_w0: float = 1.0
    anchor_w1: float = 0.3
    anchor_fade_updates: int = 1500
    anchor_lr: float = 1.0e-4
    cat_enabled: bool = True
    actor_freeze_updates: int = 50
    class_name: str = "xterra_loco.mjlab.rl.phase16h_model:AnchorPPO"


class Phase16hRunner(Phase16gRunner):
    def _exploration(self, warm: bool) -> None:
        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_param"):
            return
        p = dist.std_param
        wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        wheel[3::4] = True
        leg_lo, leg_hi = _f("XT16H_STD_LEG_MIN", 0.10), _f("XT16H_STD_LEG", 0.30)
        wh_lo, wh_hi = _f("XT16H_STD_WHEEL_MIN", 0.05), _f("XT16H_STD_WHEEL", 0.40)
        hi = torch.where(wheel, torch.full_like(p, wh_hi), torch.full_like(p, leg_hi)).detach()
        lo = torch.where(wheel, torch.full_like(p, wh_lo), torch.full_like(p, leg_lo)).detach()
        dist.std_range = [lo, hi]
        with torch.no_grad():
            p.copy_(torch.minimum(torch.maximum(p.detach(), lo), hi * 0.999))
        print(f"[INFO] Phase16h exploration: std legs {leg_lo}-{leg_hi}, wheels {wh_lo:g}-{wh_hi}; "
              f"start legs {float(p[~wheel].mean()):.3f}, wheels {float(p[wheel].mean()):.3f}")


def dhav1w_phase16h_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16g_runner_cfg(stage=stage)
    cap = min(_f("XT16H_WHEEL_CAP", WHEEL_CAP_16F), 40.0)
    old = cfg.actor
    cfg.actor = Phase16hModelCfg(
        hidden_dims=(512, 256, 128), activation="elu", obs_normalization=False,
        distribution_cfg={**(old.distribution_cfg or {}), "std_type": "scalar", "std_range": (1e-6, 0.4)},
        estimator_hidden_dims=(256, 128), estimator_activation="elu",
        estimator_target_group="estimator_target", wheel_ff=None, mirror=True, wheel_cap=cap / WHEEL_SCALE)
    cfg.algorithm = _rebuild(
        AnchorPpoAlgorithmCfg, cfg.algorithm,
        teacher_path=os.environ.get("XT16H_TEACHER", ""), anchor_w0=_f("XT16H_ANCHOR_W0", 1.0),
        anchor_w1=_f("XT16H_ANCHOR_W1", 0.3), anchor_fade_updates=int(_f("XT16H_ANCHOR_FADE", 1500)),
        anchor_lr=_f("XT16H_ANCHOR_LR", 1.0e-4), cat_enabled=True,
        actor_freeze_updates=int(_f("XT16H_FREEZE", 50)),
        learning_rate=_f("XT16H_LR", 1.0e-5), desired_kl=_f("XT16H_KL", 0.0075),
        entropy_coef=_f("XT16H_ENTROPY", 0.001), schedule="adaptive")
    cfg.obs_groups = {**dict(cfg.obs_groups), "actor": ("actor",)}
    cfg.max_iterations = int(os.environ.get("XT16H_ITERS", 3000))
    cfg.save_interval = int(os.environ.get("XT16H_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16h"
    return cfg
