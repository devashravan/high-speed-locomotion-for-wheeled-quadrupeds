"""Arm 20h (24 Nov night, ChatGPT round 30; the team lead: "launch it"): short-window launch imitation of Robust3 with flat-only
wheel-spacing guards and full obstacle / payload anchoring, from 20d @370 (the last policy with noisy E 18/18).

Evaluator handover S12 (Robust3 to 1.2 s, then 20d @370): dip 6.4 / 5.0 deg (official / noisy) vs 11.9 / 11.2, launch
thigh 0.40 / 0.40 vs 0.54 / 0.52, 100 m 17.68 / 17.58 vs 17.66 / 17.58. Arm 20f (2.5 s window) cut obstacle wheel spacing;
arm 20g (spacing rewards on every terrain + obstacle anchor) still regressed noisy E (16, 15, 12 / 18), so the new spacing
terms act on unloaded flat sprints only (not standing):
  launch BC    all 16 actions, m(t) = 1 to 0.9 s after onset, linear to 0 at 1.2 s
  fore-aft     -0.5 w_v  band +-60 mm around 537 mm on the 0.3 s mean (Arm 20g term A)
  min gap      -1.0 w_v  3-D same-side distance below 0.28 m (Arm 20g term B)
  anchors      standing BC, onset-based sprint anchor (>= 3 s after the command), obstacle / payload anchor toward @370
               with per-category deviation logging (1 obstacle launch < 3 s, 2 obstacle traversal, 3 loaded, 4 rough)
50 updates (first commitment 15 on the command line), lr 1e-5, freeze 5."""
import types

import torch


def test_launch_weight_short_window():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20h_env_cfg as h
    s = torch.tensor([-0.2, 0.0, 0.9, 1.05, 1.2, 2.0])
    assert torch.allclose(h.launch_weight_short(s), torch.tensor([0.0, 1.0, 1.0, 0.5, 0.0, 0.0]), atol=1e-6)


def test_launch_w_term(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20h_env_cfg as h
    env = types.SimpleNamespace(extras={}, num_envs=3)
    monkeypatch.setattr(h, "_since", lambda env: torch.tensor([0.5, 1.05, 0.5]))
    monkeypatch.setattr(h, "_fast_flat_unloaded", lambda env: torch.tensor([True, True, False]))
    out = h._a20h_launch_w(env)
    assert torch.allclose(env.extras["launch_w"], torch.tensor([1.0, 0.5, 0.0])) and not out.any()


def test_spacing_terms_flat_sprints_only(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20h_env_cfg as h
    env = types.SimpleNamespace(num_envs=3, device="cpu", step_dt=0.02, extras={})
    monkeypatch.setattr(h, "_sprint_mask", lambda env: torch.tensor([True, False, False]))
    pos = torch.zeros(3, 4, 3)
    pos[:, 1, 0] = -0.20                                   # left pair 0.20 m apart, right pair at 0 -> both below 0.28
    monkeypatch.setattr(h, "_spacing", lambda env: (pos, (torch.zeros(3, 2), torch.zeros(3, 2))))
    c = h._a20h_min_gap(env)
    assert c[0] > 0 and c[1] == 0 and c[2] == 0


def test_anchor2_category(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20h_env_cfg as h
    env = types.SimpleNamespace(extras={}, num_envs=5, device="cpu")
    monkeypatch.setattr(h, "_tile_col", lambda env: torch.tensor([0, 0, 1, 2, 3]))
    monkeypatch.setattr(h, "_loaded", lambda env: torch.tensor([False, False, True, False, False]))
    monkeypatch.setattr(h, "_since", lambda env: torch.tensor([1.0, 5.0, 1.0, 1.0, 9.0]))
    monkeypatch.setattr(h, "_standing", lambda env: torch.zeros(5, dtype=torch.bool))
    h._a20h_anchor2(env)
    assert env.extras["anchor2_mask"].tolist() == [True, True, True, True, True]
    assert env.extras["anchor2_cat"].tolist() == [1, 2, 3, 4, 4]


def test_per_category_mean():
    from xterra_loco.mjlab.rl.estimator import per_category_mean
    v = torch.tensor([1.0, 3.0, 5.0, 7.0])
    cats = torch.tensor([1, 1, 3, 0])
    assert per_category_mean(v, cats, (1, 2, 3)) == {1: 2.0, 3: 5.0}


def test_arm20h_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20h_env_cfg as h
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20h"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d")
    assert set(cfg.rewards) == set(base.rewards) | {"a20h_fore_aft", "a20h_min_gap"}
    assert cfg.rewards["a20h_fore_aft"].weight == -0.5 and cfg.rewards["a20h_min_gap"].weight == -1.0
    assert all(cfg.rewards[k].weight == base.rewards[k].weight and cfg.rewards[k].func is base.rewards[k].func
               for k in base.rewards)
    assert cfg.terminations["anchor_mask"].func is e._a20e_anchor_mask
    assert cfg.terminations["launch_w"].func is h._a20h_launch_w
    assert cfg.terminations["anchor2_mask"].func is h._a20h_anchor2
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.launch_bc_weight_key == "launch_w" and a.launch_bc_teacher.endswith("rith_robust3/model_1000_jit.pt")
    assert a.anchor2_mask_key == "anchor2_mask" and a.anchor2_cat_key == "anchor2_cat"
    assert a.stand_bc_mask_key == "stand_mask" and a.anchor_action_weights is None
    assert a.learning_rate == 1e-5 and a.actor_freeze_updates == 5
    assert rl.max_iterations == 50 and rl.save_interval == 5 and rl.experiment_name == "mjlab/dhav1w_phase4_arm20h"
