"""Phase14 runner config: Phase13's mirror-symmetric adaptive PPO, warm-started from ``p13_3500``.

* exploration: Phase13's noise GREW (wheels back at their 0.4 cap, entropy 4.4 -> 8.8): the
  entropy bonus 0.002 outweighed the policy loss on a warm start. Phase14: entropy 0.0003,
  caps legs 0.35 / wheels 0.25, every raw std moved inside its cap at the start (no floor).
* speed limits carried BY TERRAIN NAME from the warm-start checkpoint (Phase13's 8-type grid);
  a terrain new in Phase14 (``curbs``) starts from ``SEED_14``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase13_env_cfg import SHARE_13
from .phase13_rl_cfg import Phase13ModelCfg, Phase13Runner, dhav1w_phase13_runner_cfg, std_inside_caps
from .phase14_env_cfg import SEED_14
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def std_caps14() -> tuple[float, float]:
    return _f("XT14_STD_LEG", 0.35), _f("XT14_STD_WHEEL", 0.25)


def carry_by_name(old_names: list[str], old_grid: list[float], new_names: list[str], seed: dict) -> list[float]:
    """Speed limits for ``new_names``: the old limit where the terrain existed, else the seed."""
    old = dict(zip(old_names, (float(v) for v in old_grid)))
    return [old.get(n, float(seed.get(n, seed.get("*", 3.0)))) for n in new_names]


@dataclass
class Phase14ModelCfg(Phase13ModelCfg):
    pass


class Phase14Runner(Phase13Runner):
    def _carry_limits(self, path: str) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        term = (uenv.cfg.curriculum or {}).get("speed_levels")
        if term is None:
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        old_names = os.environ.get("XT14_WARM_TERRAINS", ",".join(SHARE_13)).split(",")
        if grid is None or len(grid) != len(old_names):
            print(f"[INFO] Phase14: no {len(old_names)}-type speed grid in {path}; limits from SEED_14")
            return
        names = list(uenv.scene.terrain.cfg.terrain_generator.sub_terrains)
        uenv._xt_speed_grid = carry_by_name(old_names, grid, names, SEED_14)
        uenv._xt_speed11_last = None
        print("[INFO] Phase14: speed limits carried by terrain name from " + path)
        term.func(uenv, torch.zeros(0, dtype=torch.long, device=uenv.device), **term.params)

    def _exploration(self, warm: bool) -> None:
        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        dist = getattr(actor, "distribution", None)
        if dist is None or not hasattr(dist, "std_param"):
            return
        p = dist.std_param
        leg_cap, wheel_cap = std_caps14()
        wheel = torch.zeros(p.numel(), dtype=torch.bool, device=p.device)
        wheel[3::4] = True
        hi = torch.where(wheel, torch.full_like(p, wheel_cap), torch.full_like(p, leg_cap)).detach()
        dist.std_range = [torch.full_like(hi, 1e-6), hi]
        with torch.no_grad():
            p.copy_(std_inside_caps(p.detach(), leg_cap, wheel_cap, None))
        print(f"[INFO] Phase14 exploration: std cap legs {leg_cap}, wheels {wheel_cap}; "
              f"start legs {float(p[~wheel].mean()):.3f}, wheels {float(p[wheel].mean()):.3f}")


def dhav1w_phase14_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase13_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase14ModelCfg, cfg.actor)
    leg_cap, wheel_cap = std_caps14()
    cfg.actor.distribution_cfg = {**cfg.actor.distribution_cfg, "std_range": (1e-6, max(leg_cap, wheel_cap))}
    cfg.algorithm.entropy_coef = _f("XT14_ENTROPY", 0.0003)
    cfg.algorithm.learning_rate = _f("XT14_LR", 1.0e-4)
    cfg.max_iterations = int(os.environ.get("XT14_ITERS", 2500))
    cfg.save_interval = int(os.environ.get("XT14_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase14"
    return cfg
