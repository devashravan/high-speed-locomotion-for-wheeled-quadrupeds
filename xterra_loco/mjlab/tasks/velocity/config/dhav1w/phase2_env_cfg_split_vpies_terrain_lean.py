"""dhav1w split-head VPIES ladder, stage 2 / Phase 2 "terrain, lean flat" (Exp
B3b): B3 (terrain, clean) with fewer envs on the flat column. Train with
:func:`.split_vpies_terrain_lean_rl_cfg.dhav1w_split_vpies_terrain_lean_ppo_runner_cfg`
(A7 actor, std cap 0.4), warm-started from A10 run
2026-11-26_10-58-24_a10_sprint ``model_200.pt``.

Builds on :func:`.phase2_env_cfg_split_vpies_terrain_clean.dhav1w_phase2_split_vpies_terrain_clean_env_cfg`.

Why: in B3 the flat decks around the blocks / potholes / hurdles fields pay
forward speed in full, and an 8 s episode at 4-6 m/s leaves a 12-30 m
obstacle field within a few seconds, so those tiles already give a lot of
flat sprinting. A quarter of the fleet on the flat column on top of that
weights training towards flat; move part of it to uneven.

Changes against B3
  1. Column proportions (envs per column; mjlab normalises them):
     flat 0.25 -> 0.15, uneven 0.25 -> 0.30, potholes 0.20, blocks
     0.15 -> 0.175, hurdles 0.15 -> 0.175. At 4096 envs: flat ~614 (B3
     1024), uneven ~1229 (B3 1024).

Note: the payload event leaves the first 20 % of envs unloaded and envs are
assigned to columns in order, so all flat envs and the first ~1/6 of the
uneven ones carry no payload (B3: 80 % of the flat envs).

Kept: everything else from B3.
"""

import dataclasses

from mjlab.envs import ManagerBasedRlEnvCfg

from .phase2_env_cfg_split_vpies_terrain_clean import dhav1w_phase2_split_vpies_terrain_clean_env_cfg

# ---- 1. column proportions ----
_PROPORTIONS = {"flat": 0.15, "uneven": 0.30, "potholes": 0.20, "blocks": 0.175, "hurdles": 0.175}


def dhav1w_phase2_split_vpies_terrain_lean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    cfg = dhav1w_phase2_split_vpies_terrain_clean_env_cfg(play=play)

    # ================= 1. column proportions =================
    gen = cfg.scene.terrain.terrain_generator
    assert list(gen.sub_terrains) == list(_PROPORTIONS), list(gen.sub_terrains)
    subs = {name: dataclasses.replace(sub, proportion=_PROPORTIONS[name]) for name, sub in gen.sub_terrains.items()}
    cfg.scene.terrain.terrain_generator = dataclasses.replace(gen, sub_terrains=subs)
    return cfg
