"""Arm 20h-R (24 Nov night, ChatGPT round 32; the team lead: "if results are promising, improve on this one instead of dropping
it"): targeted late-obstacle repair of Arm 20h. 20h @380 kept the launch gains (dip 9.8 / 8.7 deg, 100 m 17.58 / 17.49,
official /93 76) but noisy E fell 18 -> 13 / 18, all five failures wheel-wheel brushes 48-99 m into the run (12-29 s
after onset); 20h @384 cut the obstacle wheel minimum to 168.1 mm, so the repair restarts from @380.

Risk-weighted obstacle anchor: on top of the Arm 20h anchor2 loss, a second term with the same optimizer and donor,
L_risk = mean over risk samples and 16 actions of (mu - mu_370)^2, risk samples = unloaded obstacle-tile envs >= 3 s
after the command whose same-side 3-D wheel-centre distance is below 0.23 m, dilated 10 policy steps (200 ms) back in
time within the episode; skipped below 64 samples. The anchor reference (sprint anchor, anchor2, risk) is 20d @370
loaded explicitly, not the resumed @380. Rewards and launch BC unchanged; no critic warm-up; 15 updates."""
import os
import tempfile
import types

import torch


def test_dilate_back_within_episode():
    from xterra_loco.mjlab.rl.estimator import dilate_back
    m = torch.zeros(6, 2, dtype=torch.bool)
    m[4, 0] = True
    m[3, 1] = True
    d = torch.zeros(6, 2, dtype=torch.bool)
    d[1, 1] = True                                # env 1's episode ends after transition 1
    out = dilate_back(m, d, 2)
    assert out[:, 0].tolist() == [False, False, True, True, True, False]
    assert out[:, 1].tolist() == [False, False, True, True, False, False]   # does not cross the episode boundary


def test_risk_loss():
    from xterra_loco.mjlab.rl.estimator import risk_loss
    mu = torch.zeros(2, 16)
    ref = torch.cat([torch.ones(1, 16), torch.zeros(1, 16)])
    assert abs(float(risk_loss(mu, ref)) - 0.5) < 1e-7


def test_load_anchor_reference():
    from xterra_loco.mjlab.rl.estimator import load_anchor_reference
    a = torch.nn.Linear(3, 2)
    ref_src = torch.nn.Linear(3, 2)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "model_370.pt")
        torch.save({"actor_state_dict": ref_src.state_dict()}, p)
        ref = load_anchor_reference(a, p, "cpu")
    assert torch.equal(ref.weight, ref_src.weight) and not torch.equal(ref.weight, a.weight)
    assert not any(q.requires_grad for q in ref.parameters())


def test_risk_mask_term(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20hr_env_cfg as r
    env = types.SimpleNamespace(extras={}, num_envs=4, device="cpu")
    monkeypatch.setattr(r, "_tile_col", lambda env: torch.tensor([0, 0, 0, 1]))
    monkeypatch.setattr(r, "_loaded", lambda env: torch.tensor([False, False, True, False]))
    monkeypatch.setattr(r, "_since", lambda env: torch.tensor([4.0, 1.0, 4.0, 4.0]))
    pos = torch.zeros(4, 4, 3)
    pos[:, 1, 0] = -0.20                          # left pair 0.20 m apart (< 0.23)
    pos[:, 3, 0] = -0.50
    monkeypatch.setattr(r, "_spacing", lambda env: (pos, None))
    out = r._a20hr_risk(env)
    # obstacle late close | obstacle too early | loaded | flat tile
    assert env.extras["risk_mask"].tolist() == [True, False, False, False] and not out.any()


def test_arm20hr_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20hr_env_cfg as r
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20hR"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20h")
    assert set(cfg.rewards) == set(base.rewards)
    assert all(cfg.rewards[k].weight == base.rewards[k].weight for k in base.rewards)
    assert cfg.terminations["risk_mask"].func is r._a20hr_risk
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.risk_mask_key == "risk_mask" and a.risk_dilate_steps == 10 and a.risk_min_samples == 64
    assert a.anchor_ref_path.endswith("2026-11-24_20-21-56_arm20d/model_370.pt")
    assert a.launch_bc_weight_key == "launch_w" and a.anchor2_mask_key == "anchor2_mask"
    assert a.actor_freeze_updates == 0 and a.learning_rate == 1e-5
    assert rl.max_iterations == 15 and rl.save_interval == 5 and rl.experiment_name == "mjlab/dhav1w_phase4_arm20hr"
