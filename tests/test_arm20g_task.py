"""Arm 20g (24 Nov night, ChatGPT rounds 27-28; the team lead: "keep the wheel spacing near the normal standing position, not too
wide, not too close"). Measured (collab/tools/wheel_spacing.py, base frame): default pose fore-aft 537 mm, track 395 mm;
20d @370 running on flat: fore-aft median 537 (stride swing 258-785), track front 319 / rear 275; obstacles fore-aft
median ~495, min 154-188. From 20d @370, launch imitation off, all anchors at 100 % plus a second masked anchor (own Adam)
toward 20d @370 on obstacle / uneven terrain and payload envs (launches included, standing excluded). Locomotion only
(not standing):
  A  -0.5  sum_sides clip((|mean_0.3s(fore-aft_s) - 0.537| - 0.060) / 0.040, 0, 3)^2      from update 0
  B  -1.0  sum_sides clip((d_safe - d3_s) / 0.03, 0, 3)^2, d_safe 0.28 flat / 0.20 else      from update 0
  C  -0.35 sum_pairs clip((|track_p - 0.395| - 0.050) / 0.040, 0, 3)^2, x 0.15/0.35 off flat-unloaded, from update 25
75 updates, lr 1e-5, freeze 5. Hard gates: flat wheel gap >= 251 / 245 mm (official / noisy), obstacles >= 179.6 mm."""
import math
import types

import torch


def test_costs():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g
    fa = torch.tensor([[0.537, 0.597], [0.637, 0.437]])            # in band, edge, 100 mm wide, 100 mm close
    assert torch.allclose(g.fa_cost(fa), torch.tensor([0.0, 2 * 1.0]), atol=1e-5)
    d = torch.tensor([[0.30, 0.25], [0.20, 0.15]])
    safe = torch.tensor([0.28, 0.20])
    # flat: 0.25 is 30 mm under 0.28 -> 1; rough: 0.20 at the floor -> 0, 0.15 is 50 mm under -> (5/3)^2
    assert torch.allclose(g.min_cost(d, safe), torch.tensor([1.0, (0.05 / 0.03) ** 2]), atol=1e-4)
    b = torch.tensor([[0.395, 0.275], [0.445, 0.500]])              # rear 120 mm narrow -> (70/40)^2; 105 wide -> (55/40)^2
    assert torch.allclose(g.track_cost(b), torch.tensor([(0.07 / 0.04) ** 2, (0.055 / 0.04) ** 2]), atol=1e-4)


def test_base_frame_spacing_is_yaw_invariant():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g
    # wheels FL, RL, FR, RR (WHEELS order) around a base at the origin, default-like layout
    p = torch.tensor([[[0.27, 0.20, -0.4], [-0.27, 0.20, -0.4], [0.27, -0.20, -0.4], [-0.27, -0.20, -0.4]]])
    base = torch.zeros(1, 3)
    q0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    fa, tr = g.spacing_b(p, base, q0)
    assert torch.allclose(fa, torch.tensor([[0.54, 0.54]]), atol=1e-6) and torch.allclose(tr, torch.tensor([[0.40, 0.40]]), atol=1e-6)
    yaw = 0.7
    qz = torch.tensor([[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]])
    rot = torch.tensor([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    pw = (rot @ p[0].T).T[None] + torch.tensor([1.0, 2.0, 0.3])
    fa2, tr2 = g.spacing_b(pw, torch.tensor([[1.0, 2.0, 0.3]]), qz)
    assert torch.allclose(fa2, fa, atol=1e-5) and torch.allclose(tr2, tr, atol=1e-5)


def test_running_mean_window():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g
    rm = g.RunningMean(num_envs=2, width=2, window=3, device="cpu")
    on = torch.tensor([True, True])
    for k, v in enumerate((1.0, 2.0, 3.0, 4.0)):
        mean, ready = rm.update(torch.full((2, 2), v), on)
        assert ready.tolist() == [k >= 2, k >= 2]
    assert torch.allclose(mean, torch.full((2, 2), 3.0))            # last 3: 2, 3, 4
    mean, ready = rm.update(torch.full((2, 2), 9.0), torch.tensor([False, True]))
    assert ready.tolist() == [False, True]                          # env 0 not locomoting: window restarts
    mean, ready = rm.update(torch.full((2, 2), 9.0), torch.tensor([True, True]))
    assert ready.tolist() == [False, True]


def test_anchor2_mask_term(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g
    env = types.SimpleNamespace(extras={}, num_envs=4, _xt_loaded=torch.tensor([False, True, False, False]))
    monkeypatch.setattr(g, "_flat_tile", lambda env: torch.tensor([True, True, False, True]))
    monkeypatch.setattr(g, "_standing", lambda env: torch.tensor([False, False, False, True]))
    out = g._anchor2_mask_term(env)
    # flat unloaded | flat loaded | obstacle tile | standing
    assert env.extras["anchor2_mask"].tolist() == [False, True, True, False] and not out.any()


def test_estimator_anchor2_mask_exclusive():
    from xterra_loco.mjlab.rl.estimator import EstimatorPPO
    fake = types.SimpleNamespace(
        _anchor2_buf=torch.tensor([[True, True, True, True]]), _anchor_mask_key="anchor_mask",
        _anchor_mask_buf=torch.tensor([[True, False, False, False]]), _stand_key="stand_mask",
        _stand_buf=torch.tensor([[False, True, False, False]]), _launch_key="launch_w",
        _launch_w_buf=torch.tensor([[0.0, 0.0, 0.5, 0.0]]))
    assert EstimatorPPO._anchor2_mask(fake).tolist() == [[False, False, False, True]]


def test_arm20g_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20g_env_cfg as g
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d")
    new = {"a20g_fore_aft", "a20g_min_gap", "a20g_track"}
    assert set(cfg.rewards) == set(base.rewards) | new
    assert {k: cfg.rewards[k].weight for k in new} == {"a20g_fore_aft": -0.5, "a20g_min_gap": -1.0, "a20g_track": -0.35}
    assert all(cfg.rewards[k].weight == base.rewards[k].weight and cfg.rewards[k].func is base.rewards[k].func
               for k in base.rewards)
    assert cfg.terminations["anchor_mask"].func is base.terminations["anchor_mask"].func
    assert cfg.terminations["anchor2_mask"].func is g._anchor2_mask_term
    assert "a20g_stats" in cfg.curriculum
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.anchor2_mask_key == "anchor2_mask" and a.anchor2_learning_rate == 1e-5
    assert a.launch_bc_weight_key is None and a.stand_bc_mask_key == "stand_mask" and a.anchor_action_weights is None
    assert a.learning_rate == 1e-5 and a.actor_freeze_updates == 5
    assert rl.max_iterations == 75 and rl.save_interval == 5 and rl.experiment_name == "mjlab/dhav1w_phase4_arm20g"
    assert g.TRACK_FROM == 25 and g.FA_WINDOW_S == 0.3
