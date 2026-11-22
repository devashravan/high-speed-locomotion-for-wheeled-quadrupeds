"""A resume or warm start begins the adaptive learning rate where the
checkpoint's run left it (XTerraOnPolicyRunner._restore_learning_rate), not at
the cfg's 1e-3, unless --learning_rate was given (XTERRA_LR_OVERRIDE)."""

from __future__ import annotations

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)

from test_phase_head import RSI_IMIT, _runner

SAVED_LR = 2.25e-5


@pytest.fixture(scope="module")
def runners(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lr")
    donor = _runner(RSI_IMIT, tmp / "donor")
    cfg_lr = donor.alg.learning_rate
    donor.alg.learning_rate = SAVED_LR
    for g in donor.alg.optimizer.param_groups:
        g["lr"] = SAVED_LR  # as the adaptive schedule leaves it after an update
    path = tmp / "donor" / "model_100.pt"
    donor.save(str(path))
    donor.env.close()
    loader = _runner(RSI_IMIT, tmp / "loader")
    yield loader, path, cfg_lr, tmp
    loader.env.close()


def _lrs(r):
    return r.alg.learning_rate, [g["lr"] for g in r.alg.optimizer.param_groups]


def _reset(r, lr):
    r.alg.learning_rate = lr
    for g in r.alg.optimizer.param_groups:
        g["lr"] = lr


def test_cfg_starts_high_so_the_restore_matters(runners):
    _, _, cfg_lr, _ = runners
    assert cfg_lr == pytest.approx(1e-3)


def test_resume_starts_at_the_checkpoint_lr(runners, monkeypatch):
    r, path, cfg_lr, _ = runners
    monkeypatch.delenv("XTERRA_LR_OVERRIDE", raising=False)
    _reset(r, cfg_lr)
    r.load(str(path))
    lr, groups = _lrs(r)
    assert lr == pytest.approx(SAVED_LR) and groups == pytest.approx([SAVED_LR] * len(groups))


def test_warm_start_starts_at_the_donor_lr(runners, monkeypatch):
    r, path, cfg_lr, _ = runners
    monkeypatch.delenv("XTERRA_LR_OVERRIDE", raising=False)
    _reset(r, cfg_lr)
    r.warm_start(str(path))
    assert r.alg.learning_rate == pytest.approx(SAVED_LR)
    assert r.current_learning_iteration == 0


def test_command_line_learning_rate_wins(runners, monkeypatch):
    r, path, cfg_lr, _ = runners
    monkeypatch.setenv("XTERRA_LR_OVERRIDE", "1")
    _reset(r, 3e-4)  # what --learning_rate 3e-4 put in the cfg
    r.load(str(path))
    lr, groups = _lrs(r)
    assert lr == pytest.approx(3e-4) and groups == pytest.approx([3e-4] * len(groups))


def test_checkpoint_without_optimizer_lr_starts_at_the_floor(runners, monkeypatch):
    r, path, cfg_lr, tmp = runners
    monkeypatch.delenv("XTERRA_LR_OVERRIDE", raising=False)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for g in ckpt["optimizer_state_dict"]["param_groups"]:
        del g["lr"]
    bare = tmp / "bare.pt"
    torch.save(ckpt, bare)
    _reset(r, cfg_lr)
    r.warm_start(str(bare))  # weights only: the optimizer state is not loaded
    assert r.alg.learning_rate == pytest.approx(1e-5)
