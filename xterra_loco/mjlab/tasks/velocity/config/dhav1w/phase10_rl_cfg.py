"""Phase10 runner config: Phase8's adaptive PPO with a mirror-symmetric actor.

The runner installs the env's left/right mirror into the actor (see
``rl/phase10_model.py``) and, on a warm start that carried the donor's terrain
assignment, moves robots onto the flat column up to Phase10's flat share.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from mjlab.rl import RslRlOnPolicyRunnerCfg

from .phase8_rl_cfg import Phase8ModelCfg, Phase8Runner, dhav1w_phase8_runner_cfg
from .phase10_env_cfg import FLAT_SHARE_10
from .rl_cfg import _rebuild


@dataclass
class Phase10ModelCfg(Phase8ModelCfg):
    mirror: bool = True
    class_name: str = "xterra_loco.mjlab.rl.phase10_model:MirrorPhaseAdaptiveModel"


class Phase10Runner(Phase8Runner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        super().__init__(env, train_cfg, log_dir, device, **kwargs)
        from xterra_loco.mjlab.rl.phase10_model import mirror_maps_from_env

        actor = getattr(self.alg, "_raw_actor", None) or self.alg.get_policy()
        if getattr(actor, "mirror", False):
            actor.set_mirror_maps(mirror_maps_from_env(self.env, actor._mirror_groups))
            print("[INFO] Phase10: mirror-symmetric actor active (mean = 1/2 [f(s) + M_a f(M_s s)])")
        if not os.environ.get("XTERRA_RESUME_FROM"):
            self._flat_share(FLAT_SHARE_10)

    def _flat_share(self, share: float) -> None:
        uenv = getattr(self.env, "unwrapped", self.env)
        terrain = getattr(getattr(uenv, "scene", None), "terrain", None)
        gen = getattr(getattr(uenv.cfg.scene, "terrain", None), "terrain_generator", None)
        if terrain is None or gen is None or getattr(terrain, "terrain_types", None) is None:
            return
        if not uenv.cfg.curriculum:
            return
        names = list(gen.sub_terrains.keys())
        if "flat" not in names or int(terrain.terrain_origins.shape[1]) != len(names):
            return
        flat = names.index("flat")
        types = terrain.terrain_types
        need = int(round(share * types.numel())) - int((types == flat).sum())
        if need <= 0:
            return
        others = (types != flat).nonzero(as_tuple=False).flatten()
        pick = others[torch.randperm(others.numel(), device=others.device)[:need]]
        types[pick] = flat
        terrain.env_origins[pick] = terrain.terrain_origins[terrain.terrain_levels[pick], types[pick]]
        print(f"[INFO] Phase10: {need} robots moved to the flat column "
              f"(flat share {float((types == flat).float().mean()):.2f})")


def dhav1w_phase10_runner_cfg(stage: int = 7) -> RslRlOnPolicyRunnerCfg:
    cfg = dhav1w_phase8_runner_cfg(stage=stage)
    cfg.actor = _rebuild(Phase10ModelCfg, cfg.actor)
    cfg.max_iterations = int(os.environ.get("XT10_ITERS", 4000))
    cfg.experiment_name = "mjlab/dhav1w_phase10"
    return cfg
