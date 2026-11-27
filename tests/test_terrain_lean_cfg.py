"""Exp B3b "terrain, lean flat": only the column proportions change against
B3 (no simulator)."""

import dataclasses

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_clean import (
    dhav1w_phase2_split_vpies_terrain_clean_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_lean import (
    dhav1w_phase2_split_vpies_terrain_lean_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_clean_rl_cfg import (
    dhav1w_split_vpies_terrain_clean_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_lean_rl_cfg import (
    dhav1w_split_vpies_terrain_lean_ppo_runner_cfg,
)


def test_only_proportions_change_against_b3():
    for play in (False, True):
        a = dhav1w_phase2_split_vpies_terrain_clean_env_cfg(play=play)
        b = dhav1w_phase2_split_vpies_terrain_lean_env_cfg(play=play)
        for part in ("observations", "actions", "terminations", "events", "commands", "rewards", "curriculum"):
            assert repr(getattr(a, part)) == repr(getattr(b, part)), part
        ga, gb = a.scene.terrain.terrain_generator, b.scene.terrain.terrain_generator
        assert {n: s.proportion for n, s in gb.sub_terrains.items()} == {
            "flat": 0.15, "uneven": 0.30, "potholes": 0.20, "blocks": 0.175, "hurdles": 0.175}
        assert abs(sum(s.proportion for s in gb.sub_terrains.values()) - 1.0) < 1e-9
        for n in ga.sub_terrains:
            assert repr(dataclasses.replace(ga.sub_terrains[n], proportion=0.0)) == repr(
                dataclasses.replace(gb.sub_terrains[n], proportion=0.0)), n
        assert repr(dataclasses.replace(ga, sub_terrains={})) == repr(dataclasses.replace(gb, sub_terrains={}))


def test_rl_cfg_is_b3_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_clean_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_lean_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_lean"
    da.pop("experiment_name")
    assert da == db
