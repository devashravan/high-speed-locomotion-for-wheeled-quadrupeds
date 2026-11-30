"""Phase16b runner config: Phase16's runner warm-started from p16_1000, with the wheel-capped actor.

* actor: ``WheelCapMirrorModel`` (``rl/phase16b_model.py``) = p16_1000's network (Phase10 mirror
  actor, loads strictly) + a hard 38 rad/s cap on the four wheel targets, exported with the policy.
* speed limits carried by terrain name from p16_1000 (Phase16's runner), then held under the
  5 m/s ceiling by the speed curriculum.
* exploration, lr, entropy as Phase16 (legs std 0.20-0.35, lr 1e-4, entropy 0.0005); 3000 iterations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase16_rl_cfg import Phase16ModelCfg, Phase16Runner, dhav1w_phase16_runner_cfg
from .phase16b_env_cfg import WHEEL_CAP_16B, WHEEL_SCALE
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase16bModelCfg(Phase16ModelCfg):
    wheel_cap: float = WHEEL_CAP_16B / WHEEL_SCALE          # action units (38 rad/s / 5)
    class_name: str = "xterra_loco.mjlab.rl.phase16b_model:WheelCapMirrorModel"


class Phase16bRunner(Phase16Runner):
    def _exploration(self, warm: bool) -> None:
        """Phase16's std bounds with a wheel FLOOR of 0.05 (Phase16: 1e-6). Under the wheel cap the
        wheel std collapsed toward 1e-6 and PPO's ratio exp(logp_new - logp_old) overflowed."""
        import torch

        from .phase14_rl_cfg import std_caps14

        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_param"):
            return
        p = dist.std_param
        leg_cap, wheel_cap = std_caps14()
        leg_min, wheel_min = _f("XT16_STD_LEG_MIN", 0.20), _f("XT16B_STD_WHEEL_MIN", 0.05)
        wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        wheel[3::4] = True
        hi = torch.where(wheel, torch.full_like(p, wheel_cap), torch.full_like(p, leg_cap)).detach()
        lo = torch.where(wheel, torch.full_like(p, wheel_min), torch.full_like(p, leg_min)).detach()
        dist.std_range = [lo, hi]
        with torch.no_grad():
            p.copy_(torch.minimum(torch.maximum(p.detach(), lo), hi * 0.999))
        print(f"[INFO] Phase16b exploration: std legs {leg_min}-{leg_cap}, wheels {wheel_min:g}-{wheel_cap}; "
              f"start legs {float(p[~wheel].mean()):.3f}, wheels {float(p[wheel].mean()):.3f}")


def dhav1w_phase16b_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase16_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase16bModelCfg, cfg.actor,
                         wheel_cap=_f("XT16B_WHEEL_CAP", WHEEL_CAP_16B) / WHEEL_SCALE)
    cfg.algorithm.entropy_coef = _f("XT16B_ENTROPY", 0.0005)
    cfg.algorithm.learning_rate = _f("XT16B_LR", 1.0e-4)
    cfg.max_iterations = int(os.environ.get("XT16B_ITERS", 3000))
    cfg.save_interval = int(os.environ.get("XT16B_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16b"
    return cfg
