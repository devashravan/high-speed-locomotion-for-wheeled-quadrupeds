"""Phase4-FastV70/V75 reset: a share of flat-column robots is aimed at the random_rough column."""
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_fast_env_cfg as fc


def _env(n, types, x):
    terrain = SimpleNamespace(terrain_types=torch.tensor(types))
    return SimpleNamespace(device="cpu", scene=SimpleNamespace(terrain=terrain, env_origins=torch.stack(
        [torch.tensor(x, dtype=torch.float), torch.zeros(n), torch.zeros(n)], dim=1)))


def _run(monkeypatch, env, frac):
    calls = []
    monkeypatch.setattr(fc, "reset_root_state_uniform", lambda e, ids, pose, vel: calls.append((ids.tolist(), pose)))
    monkeypatch.setattr(fc, "MIXED_FINISH_FRAC", frac)
    pose = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)}
    fc._reset_mixed_finish(env, torch.arange(env.scene.terrain.terrain_types.numel()), pose, {})
    return calls, pose


def test_all_flat_aimed_when_frac_1(monkeypatch):
    env = _env(4, [0, 0, 1, 4], [-10.0, 10.0, -10.0, 10.0])
    calls, pose = _run(monkeypatch, env, 1.0)
    by_ids = {tuple(ids): p for ids, p in calls}
    assert by_ids[(2, 3)] is pose                                  # rough / obstacle columns untouched
    a = math.asin(12 / 90)
    assert by_ids[(0,)]["yaw"] == (a, a) and by_ids[(0,)]["y"] == (0.0, 0.0)          # -x half heads +x
    assert by_ids[(1,)]["yaw"] == (math.pi - a, math.pi - a)                         # +x half heads -x
    assert by_ids[(0,)]["x"] == (-0.5, 0.5)                          # other ranges kept


def test_none_aimed_when_frac_0(monkeypatch):
    env = _env(3, [0, 0, 0], [-1.0, 1.0, 2.0])
    calls, pose = _run(monkeypatch, env, 0.0)
    assert calls == [([0, 1, 2], pose)]


def test_v70_v75_use_it_v65_does_not():
    for stage, want in (("V65", False), ("V70", True), ("V75", True)):
        cfg = fc._fast_env_cfg(False, fc.FAST_STAGES[stage])
        assert (cfg.events["reset_base"].func is fc._reset_mixed_finish) is want, stage


def test_v70r_dashes_on_flat_and_obstacles():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
    cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV70R")
    tw = cfg.commands["twist"]
    assert tw.dash_terrains == ("flat", "obstacles") and tw.dash_range == fc.FAST_STAGES["V70"]
    assert tw.rel_dash_envs == fc.LATE_DASH_FRAC
    assert cfg.events["reset_base"].func is fc._reset_mixed_finish
    assert load_rl_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV70R").algorithm.desired_kl == fc.LATE_DESIRED_KL
    assert load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-FastV70").commands["twist"].dash_terrains == ("flat",)
