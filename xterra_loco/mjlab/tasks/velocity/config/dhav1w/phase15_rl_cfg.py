"""Phase15 runner config: Phase14's runner, warm-started from ``p14_1500``.

* speed limits carried BY TERRAIN NAME from the warm-start checkpoint (Phase14's 9-type grid);
  the new ``blocks`` tile starts from ``SEED_15`` (3.0 m/s).
* exploration as Phase14 (entropy 0.0003, caps legs 0.35 / wheels 0.25): it fell as intended.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase14_env_cfg import SHARE_14
from .phase14_rl_cfg import Phase14ModelCfg, Phase14Runner, carry_by_name, dhav1w_phase14_runner_cfg
from .phase15_env_cfg import SEED_15
from .rl_cfg import _rebuild


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


@dataclass
class Phase15ModelCfg(Phase14ModelCfg):
    pass


class Phase15Runner(Phase14Runner):
    def _carry_limits(self, path: str) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        term = (uenv.cfg.curriculum or {}).get("speed_levels")
        if term is None:
            return
        ck = torch.load(path, map_location="cpu", weights_only=False)
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        old_names = os.environ.get("XT15_WARM_TERRAINS", ",".join(SHARE_14)).split(",")
        if grid is None or len(grid) != len(old_names):
            print(f"[INFO] Phase15: no {len(old_names)}-type speed grid in {path}; limits from SEED_15")
            return
        names = list(uenv.scene.terrain.cfg.terrain_generator.sub_terrains)
        uenv._xt_speed_grid = carry_by_name(old_names, grid, names, SEED_15)
        uenv._xt_speed11_last = None
        print("[INFO] Phase15: speed limits carried by terrain name from " + path)
        term.func(uenv, torch.zeros(0, dtype=torch.long, device=uenv.device), **term.params)


def dhav1w_phase15_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg =dhav1w_phase14_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase15ModelCfg, cfg.actor)
    cfg.algorithm.entropy_coef = _f("XT15_ENTROPY", 0.0003)
    cfg.algorithm.learning_rate = _f("XT15_LR", 1.0e-4)
    cfg.max_iterations = int(os.environ.get("XT15_ITERS", 2000))
    cfg.save_interval = int(os.environ.get("XT15_SAVE_EVERY", 100))
    cfg.experiment_name = "mjlab/dhav1w_phase15"
    return cfg
