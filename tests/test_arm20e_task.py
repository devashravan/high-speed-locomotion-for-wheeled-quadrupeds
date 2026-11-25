"""Arm 20e (24 Nov evening, ChatGPT round 24): launch nose dip first, then the launch and cruise leg tuck, staged.

Measured on the evaluator (collab/tools/launch_timeline.py, 20d @370 and parent 16b @349): in the first 2.5 s after the
command the nose dips to +12 deg (evaluator pitch = asin(-R[2,0]), + = nose down) while the front thighs swing back to
+0.54 rad past default (corr 0.71-0.78); vx stalls at ~3.0 m/s through the dip; 67-93 % of all front-thigh samples above
+0.40 rad lie in the launch. Cruise: front thigh p95 +0.40, min same-side wheel gap 251-259 mm.

Training clock fix: twist.dash_time counts from the episode start, so in the Arm 20a stand episodes the sprint anchor
(dash_time >= 3 s) covered most or all of the launch and the launch nose_down branch (dash_time < 3 s) fired while still
standing. Arm 20e measures from command onset: since = min(dash_time, t - stand).

Terms on unloaded fast flat sprints (w_v = 1):
  dip           -1.0  clip((pitch_deg - 4) / 5, 0, 2)^2         launch (0 <= since < 3 s), from update 0; replaces nose_down
                                                                there for this cohort (nose_down kept everywhere else)
  launch thigh  -0.5  sum_FL,FR clip((dq - 0.35) / 0.15, 0, 2)^2 launch, from update 25
  cruise thigh  -1.0  sum_FL,FR clip((dq - 0.25) / 0.15, 0, 2)^2 cruise (since >= 3 s), from update 50
  wheel gap     -0.4  sum_sides clip((0.30 - d) / 0.04, 0, 2)^2  cruise, from update 50
Sprint anchor: onset-based mask (no anchoring in the first 3 s after the command); front thigh and calf actions weighted 0
from update 50. Parent 20d @370, lr 1e-5, freeze 5, standing imitation unchanged, 100 updates, save every 5."""
import math
import types

import torch


def test_since_onset():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    dash = torch.tensor([4.0, 4.0, 1.5, 2.0])
    t = torch.tensor([4.0, 4.0, 7.0, 2.0])
    stand = torch.tensor([3.0, 1.0, 3.0, 0.0])
    # stand 3 s, 1 s after the command | stand 1 s | new dash drawn mid-episode after a stand | no stand
    assert torch.allclose(e.since_onset(dash, t, stand), torch.tensor([1.0, 3.0, 1.5, 2.0]))
    # still standing: negative
    assert float(e.since_onset(torch.tensor([0.5]), torch.tensor([0.5]), torch.tensor([3.0]))) < 0


def test_dip_cost():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    deg = torch.tensor([-5.0, 4.0, 6.0, 12.0, 14.0, 30.0])
    c = e.dip_cost(torch.deg2rad(deg))
    assert torch.allclose(c, torch.tensor([0.0, 0.0, 0.16, 2.56, 4.0, 4.0]), atol=1e-4)


def test_thigh_and_gap_costs():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    dq = torch.tensor([[0.54, 0.20], [0.35, 0.65]])
    c = e.excess_cost(dq, 0.35)
    assert torch.allclose(c, torch.tensor([(0.19 / 0.15) ** 2, 4.0]), atol=1e-4)    # second: 0 + clipped 2^2
    g = e.gap_cost(torch.tensor([0.31, 0.30, 0.26, 0.10]))
    assert torch.allclose(g, torch.tensor([0.0, 0.0, 1.0, 4.0]), atol=1e-4)


def test_run_update_phases():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    env = types.SimpleNamespace(common_step_counter=1000)
    assert e.run_update(env) == 0                                   # first call records this run's start
    env.common_step_counter = 1000 + 25 * e.STEPS_PER_UPDATE - 1
    assert e.run_update(env) == 24
    env.common_step_counter = 1000 + 50 * e.STEPS_PER_UPDATE
    assert e.run_update(env) == 50


def _fake_env(pitch_deg, since, fast, update, dq_front=(0.0, 0.0)):
    n = len(pitch_deg)
    g_x = torch.sin(torch.deg2rad(torch.tensor(pitch_deg)))
    data = types.SimpleNamespace(
        projected_gravity_b=torch.stack([g_x, torch.zeros(n), -torch.cos(torch.asin(g_x))], dim=1),
        joint_pos=torch.tensor([list(dq_front)] * n), default_joint_pos=torch.zeros(n, 2))
    env = types.SimpleNamespace(num_envs=n, device="cpu", scene={"robot": types.SimpleNamespace(data=data)},
                                common_step_counter=update * 48, _xt_a20e_t0=0)
    env._a20e_test = (torch.tensor(since), torch.tensor(fast))
    return env


def test_dip_term_masks_launch_only(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    env = _fake_env([12.0, 12.0, 12.0, 12.0], [1.0, -0.5, 3.5, 1.0], [True, True, True, False], update=0)
    monkeypatch.setattr(e, "_since", lambda env: env._a20e_test[0])
    monkeypatch.setattr(e, "_fast_flat_unloaded", lambda env: env._a20e_test[1])
    c = e._a20e_dip(env)
    # launching | still standing | cruising | not in the cohort
    assert torch.allclose(c, torch.tensor([2.56, 0.0, 0.0, 0.0]), atol=1e-3)


def test_nose_down_replaced_in_cohort_launch(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    env = _fake_env([12.0] * 3, [1.0, 3.5, 1.0], [True, True, False], update=0)
    monkeypatch.setattr(e, "_since", lambda env: env._a20e_test[0])
    monkeypatch.setattr(e, "_fast_flat_unloaded", lambda env: env._a20e_test[1])
    monkeypatch.setattr(e, "_pitch_cost", lambda env: torch.ones(env.num_envs))
    assert e._a20e_nose_down(env).tolist() == [0.0, 1.0, 1.0]


def test_thigh_terms_staged(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    monkeypatch.setattr(e, "_since", lambda env: env._a20e_test[0])
    monkeypatch.setattr(e, "_fast_flat_unloaded", lambda env: env._a20e_test[1])
    monkeypatch.setattr(e, "_thigh_ids", lambda env: [0, 1])
    for upd, launch_on, cruise_on in ((10, False, False), (30, True, False), (60, True, True)):
        env = _fake_env([0.0, 0.0], [1.0, 4.0], [True, True], update=upd, dq_front=(0.50, 0.50))
        lt = e._a20e_launch_thigh(env)
        ct = e._a20e_cruise_thigh(env)
        exp_l = 2 * (0.15 / 0.15) ** 2 if launch_on else 0.0           # launch env only, both thighs 0.15 over 0.35
        exp_c = 2 * (0.25 / 0.15) ** 2 if cruise_on else 0.0           # cruise env only, both thighs 0.25 over 0.25
        assert torch.allclose(lt, torch.tensor([exp_l, 0.0]), atol=1e-4), (upd, lt)
        assert torch.allclose(ct, torch.tensor([0.0, exp_c]), atol=1e-4), (upd, ct)


def test_anchor_mask_onset_based(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    env = types.SimpleNamespace(extras={}, num_envs=3)

    def fake_anchor(env, flat_col):
        env.extras["anchor_mask"] = torch.tensor([True, True, False])
        return torch.zeros(3, dtype=torch.bool)

    monkeypatch.setattr(e, "_anchor_mask", fake_anchor)
    monkeypatch.setattr(e, "_since", lambda env: torch.tensor([1.0, 3.2, 5.0]))
    out = e._a20e_anchor_mask(env, 1)
    assert env.extras["anchor_mask"].tolist() == [False, True, False] and not out.any()


def test_arm20e_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20e"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d")
    new = {"a20e_dip", "a20e_launch_thigh", "a20e_cruise_thigh", "a20e_gap"}
    assert set(cfg.rewards) == set(base.rewards) | new
    w = {k: cfg.rewards[k].weight for k in new}
    assert w == {"a20e_dip": -1.0, "a20e_launch_thigh": -0.5, "a20e_cruise_thigh": -1.0, "a20e_gap": -0.4}
    assert cfg.rewards["nose_down"].func is e._a20e_nose_down
    assert cfg.rewards["nose_down"].weight == base.rewards["nose_down"].weight
    assert cfg.terminations["anchor_mask"].func is e._a20e_anchor_mask
    assert cfg.terminations["anchor_mask"].params == base.terminations["anchor_mask"].params
    assert list(cfg.terminations) == list(base.terminations)          # stand_mask still after anchor_mask
    assert cfg.rewards["a20c_stand_height"].params["target"] == 0.41
    assert "a20e_stats" in cfg.curriculum
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.anchor_action_weights == tuple(0.0 if i in (1, 2, 5, 6) else 1.0 for i in range(16))
    assert a.anchor_weights_from_update == 50
    assert a.stand_bc_mask_key == "stand_mask" and a.learning_rate == 1e-5 and a.actor_freeze_updates == 5
    assert rl.max_iterations == 100 and rl.save_interval == 5
    assert rl.experiment_name == "mjlab/dhav1w_phase4_arm20e"
    assert math.isclose(e.DIP_FREE_DEG, 4.0) and math.isclose(e.DIP_SCALE_DEG, 5.0)
