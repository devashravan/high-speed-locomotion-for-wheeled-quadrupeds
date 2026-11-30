"""Phase16 runner config: Phase15's runner, warm-started from ``p15_1000``.

* exploration kept alive: Phase15's leg std shrank 0.21 -> 0.15 (entropy -1.0 -> -5.3) and the
  run stopped finding speed after ~1400 iterations. Phase16: leg std FLOOR 0.20 (caps unchanged:
  legs 0.35, wheels 0.25), entropy 0.0005 (was 0.0003).
* longer run: 6000 iterations (Phase15: 2000), a checkpoint every 100.
* speed limits carried by terrain name from the warm-start checkpoint (same 10 tiles as Phase15).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase14_rl_cfg import carry_by_name, std_caps14
from .phase15_env_cfg import SHARE_15
from .phase15_rl_cfg import Phase15ModelCfg, Phase15Runner, dhav1w_phase15_runner_cfg
from .phase16_env_cfg import SEED_16
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def std_floor16() -> tuple[float, float]:
    """(legs, wheels) lower bounds on the action std."""
    return _f("XT16_STD_LEG_MIN", 0.20), _f("XT16_STD_WHEEL_MIN", 1e-6)


@dataclass
class Phase16ModelCfg(Phase15ModelCfg):
    pass


class Phase16Runner(Phase15Runner):
    def _carry_limits(self, path: str) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        term = (uenv.cfg.curriculum or {}).get("speed_levels")
        if term is None:
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        old_names = os.environ.get("XT16_WARM_TERRAINS", ",".join(SHARE_15)).split(",")
        if grid is None or len(grid) != len(old_names):
            print(f"[INFO] Phase16: no {len(old_names)}-type speed grid in {path}; limits from SEED_16")
            return
        names = list(uenv.scene.terrain.cfg.terrain_generator.sub_terrains)
        uenv._xt_speed_grid = carry_by_name(old_names, grid, names, SEED_16)
        uenv._xt_speed11_last = None
        print("[INFO] Phase16: speed limits carried by terrain name from " + path)
        term.func(uenv, torch.zeros(0, dtype=torch.long, device=uenv.device), **term.params)

    def _exploration(self, warm: bool) -> None:
        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_param"):
            return
        p = dist.std_param
        leg_cap, wheel_cap = std_caps14()
        leg_min, wheel_min = std_floor16()
        wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        wheel[3::4] = True
        hi = torch.where(wheel, torch.full_like(p, wheel_cap), torch.full_like(p, leg_cap)).detach()
        lo = torch.where(wheel, torch.full_like(p, wheel_min), torch.full_like(p, leg_min)).detach()
        dist.std_range = [lo, hi]
        with torch.no_grad():
            p.copy_(torch.minimum(torch.maximum(p.detach(), lo), hi * 0.999))
        print(f"[INFO] Phase16 exploration: std legs {leg_min}-{leg_cap}, wheels {wheel_min:g}-{wheel_cap}; "
              f"start legs {float(p[~wheel].mean()):.3f}, wheels {float(p[wheel].mean()):.3f}")


def dhav1w_phase16_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase15_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase16ModelCfg, cfg.actor)
    cfg.algorithm.entropy_coef = _f("XT16_ENTROPY", 0.0005)
    cfg.algorithm.learning_rate = _f("XT16_LR", 1.0e-4)
    cfg.max_iterations = int(os.environ.get("XT16_ITERS", 6000))
    cfg.save_interval = int(os.environ.get("XT16_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase16"
    return cfg
