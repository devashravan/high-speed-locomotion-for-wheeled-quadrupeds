"""Unit tests for the non-finite observation guard (xterra_loco/mjlab/rl/obs_guard.py).

CPU only, loaded by file path (the rl package __init__ imports mjlab).

    pytest tests/test_obs_guard.py -q
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from tensordict import TensorDict

_p = Path(__file__).resolve().parents[1] / "xterra_loco/mjlab/rl/obs_guard.py"
_spec = importlib.util.spec_from_file_location("obs_guard", _p)
og = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(og)

ACTIVE = {"actor": ["a0", "a1"], "critic": ["base_lin_vel", "height_scan", "foot"]}
DIMS = {"actor": [(3,), (2,)], "critic": [(3,), (4,), (2, 3)]}
N = 5


def _step_factory(critic):
    def step(actions):
        obs = TensorDict(
            {"actor": torch.ones(N, 5), "critic": critic.clone()}, batch_size=[N]
        )
        return obs, torch.zeros(N), torch.zeros(N, dtype=torch.long), {"log": {}}

    return step


def test_slices():
    s = og.term_slices(ACTIVE, DIMS)
    assert s["critic"] == [("base_lin_vel", 0, 3), ("height_scan", 3, 7), ("foot", 7, 13)]


def test_finite_obs_untouched():
    critic = torch.randn(N, 13)
    obs, _, _, extras = og.guard_step(_step_factory(critic), og.term_slices(ACTIVE, DIMS))(None)
    assert torch.equal(obs["critic"], critic)
    assert extras["log"][og.LOG_KEY].item() == 0.0


def test_nonfinite_replaced_counted_and_named(capsys):
    critic = torch.randn(N, 13)
    critic[1, 4] = float("nan")  # height_scan
    critic[3, 8] = float("inf")  # foot
    critic[3, 0] = float("-inf")  # base_lin_vel
    obs, _, _, extras = og.guard_step(_step_factory(critic), og.term_slices(ACTIVE, DIMS))(None)
    out = obs["critic"]
    assert torch.isfinite(out).all()
    assert out[1, 4] == 0.0 and out[3, 8] == 100.0 and out[3, 0] == -100.0
    keep = torch.isfinite(critic)
    assert torch.equal(out[keep], critic[keep])
    assert extras["log"][og.LOG_KEY].item() == 2.0
    msg = capsys.readouterr().out
    assert "critic/height_scan" in msg and "critic/foot" in msg and "critic/base_lin_vel" in msg
    assert "actor/" not in msg


def test_reports_are_rate_limited(capsys):
    critic = torch.zeros(N, 13)
    critic[0, 0] = float("nan")
    g = og.guard_step(_step_factory(critic), og.term_slices(ACTIVE, DIMS), max_reports=2)
    for _ in range(5):
        obs, _, _, extras = g(None)
        assert torch.isfinite(obs["critic"]).all() and extras["log"][og.LOG_KEY].item() == 1.0
    assert capsys.readouterr().out.count("[WARN] non-finite obs") == 2
