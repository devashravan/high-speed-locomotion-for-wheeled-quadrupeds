"""TerrainCurriculumMixin: terrain levels/columns survive save -> resume (CPU, no simulator).

    pytest tests/test_terrain_persistence.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.rl.runner import TerrainCurriculumMixin, XTerraMoeRunner, XTerraVelocityEstimatorRunner

ROWS, COLS, N = 20, 5, 64


def _runner(seed: int):
    g = torch.Generator().manual_seed(seed)
    terrain = SimpleNamespace(
        terrain_origins=torch.randn(ROWS, COLS, 3, generator=g),
        terrain_levels=torch.randint(0, ROWS, (N,), generator=g),
        terrain_types=torch.randint(0, COLS, (N,), generator=g),
        env_origins=torch.zeros(N, 3),
    )
    uenv = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), num_envs=N, device="cpu",
                           cfg=SimpleNamespace(curriculum={"terrain_levels": object()}))
    r = TerrainCurriculumMixin.__new__(TerrainCurriculumMixin)
    r.env = uenv
    return r, terrain


def test_both_runners_persist_terrain():
    assert issubclass(XTerraMoeRunner, TerrainCurriculumMixin)
    assert issubclass(XTerraVelocityEstimatorRunner, TerrainCurriculumMixin)


def test_save_then_resume_restores_levels_columns_and_origins(tmp_path):
    path = str(tmp_path / "model_10.pt")
    torch.save({"actor_state_dict": {}}, path)
    saver, saved = _runner(0)
    saver._save_terrain(path)
    assert torch.load(path, weights_only=False)["actor_state_dict"] == {}  # checkpoint kept

    resumer, fresh = _runner(1)
    fresh.terrain_origins = saved.terrain_origins.clone()
    resumer._load_terrain(path)
    assert torch.equal(fresh.terrain_levels, saved.terrain_levels)
    assert torch.equal(fresh.terrain_types, saved.terrain_types)
    assert torch.equal(fresh.env_origins, saved.terrain_origins[saved.terrain_levels, saved.terrain_types])


def test_old_checkpoint_without_levels_leaves_the_fresh_ones(tmp_path, capsys):
    path = str(tmp_path / "model_4999.pt")
    torch.save({"actor_state_dict": {}}, path)
    r, terrain = _runner(2)
    before = terrain.terrain_levels.clone()
    r._load_terrain(path)
    assert torch.equal(terrain.terrain_levels, before)
    assert "restart at row 0" in capsys.readouterr().out
