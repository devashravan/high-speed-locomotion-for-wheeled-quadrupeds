"""Arm 20f (24 Nov evening, ChatGPT rounds 25-26): closed-loop launch imitation of teammate A's Robust3.

Evaluator handover test: Robust3 driving the first 2.5 s after the command (fade 2.0 -> 2.5 s), then 20d @370: 100 m
17.48 / 17.32 s (official / noisy) against 17.66 / 17.58, nose dip 7.0 / 5.1 deg against 11.9 / 11.2, cruise unchanged;
leg-only handover worse, so all 16 actions are imitated. Robust3 reads the same 60-dim frame as our actor with 12 frames
of history instead of 6. The teacher history is built inside EstimatorPPO from the newest frame of the actor's own (noisy)
observation, so teacher and student see the same noise realisation (round 26), and reset envs are backfilled like
mjlab's history buffer. Launch BC: lam * mean over masked samples and 16 actions of m(t) (mu - a_teacher)^2, own Adam
lr 1e-5, m(t) = 1 for 0 <= t <= 2.0 s after onset, linear to 0 at 2.5 s; unloaded fast flat sprints only; exclusive with
the standing BC and sprint anchor masks; skipped during the freeze. Parent 20d @370, exact 20d rewards, 75 updates."""
import types

import torch

DIMS = (3, 3, 3, 16, 16, 16, 3)


def _term_major(frames, dims=DIMS):
    """frames [N, H, 60] oldest first -> term-major oldest-first flat [N, H*60] (the deploy / mjlab layout)."""
    out, off = [], 0
    for w in dims:
        out.append(frames[:, :, off:off + w].reshape(frames.shape[0], -1))
        off += w
    return torch.cat(out, dim=1)


def test_launch_weight():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20f_env_cfg as f
    s = torch.tensor([-0.5, 0.0, 1.0, 2.0, 2.25, 2.5, 3.0])
    assert torch.allclose(f.launch_weight(s), torch.tensor([0.0, 1.0, 1.0, 1.0, 0.5, 0.0, 0.0]), atol=1e-6)


def test_teacher_history_newest_frame_and_layout():
    from xterra_loco.mjlab.rl.estimator import TeacherHistory
    n, h_s = 2, 6
    frames = torch.arange(n * 14 * 60, dtype=torch.float32).view(n, 14, 60)
    th = TeacherHistory(DIMS, history=12)
    for k in range(14):                          # student obs at step k: last 6 frames (backfilled at the start)
        lo = max(k - h_s + 1, 0)
        window = frames[:, lo:k + 1]
        if window.shape[1] < h_s:
            window = torch.cat([window[:, :1].expand(n, h_s - window.shape[1], 60), window], dim=1)
        student = _term_major(window)
        assert torch.equal(TeacherHistory.newest(student, DIMS), frames[:, k])
        th.push(TeacherHistory.newest(student, DIMS), reset=torch.tensor([k == 0, k == 0]))
    exp = _term_major(frames[:, 2:14])            # last 12 frames
    assert torch.equal(th.input(), exp)


def test_teacher_history_backfills_on_reset():
    from xterra_loco.mjlab.rl.estimator import TeacherHistory
    th = TeacherHistory(DIMS, history=12)
    a = torch.ones(2, 60)
    th.push(a, reset=torch.tensor([True, True]))
    th.push(2 * a, reset=torch.tensor([False, False]))
    th.push(5 * a, reset=torch.tensor([True, False]))     # env 0 starts a new episode: all 12 frames = its first frame
    frames0 = torch.full((1, 12, 60), 5.0)
    frames1 = torch.cat([torch.ones(1, 10, 60), torch.full((1, 1, 60), 2.0), torch.full((1, 1, 60), 5.0)], dim=1)
    assert torch.equal(th.input()[0:1], _term_major(frames0))
    assert torch.equal(th.input()[1:2], _term_major(frames1))


def test_launch_bc_loss():
    from xterra_loco.mjlab.rl.estimator import launch_bc_loss
    mu = torch.zeros(2, 16)
    tgt = torch.ones(2, 16)
    w = torch.tensor([1.0, 0.5])
    assert abs(float(launch_bc_loss(mu, tgt, w)) - 0.75) < 1e-7          # mean over 2 samples x 16 actions of w * 1


def test_launch_w_term(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20f_env_cfg as f
    env = types.SimpleNamespace(extras={}, num_envs=4)
    monkeypatch.setattr(f, "_since", lambda env: torch.tensor([1.0, 2.25, -0.3, 1.0]))
    monkeypatch.setattr(f, "_fast_flat_unloaded", lambda env: torch.tensor([True, True, True, False]))
    out = f._launch_w_term(env)
    assert torch.allclose(env.extras["launch_w"], torch.tensor([1.0, 0.5, 0.0, 0.0])) and not out.any()


def test_arm20f_wiring():
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20f_env_cfg as f
    name = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20f"
    cfg = load_env_cfg(name)
    base = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d")
    assert set(cfg.rewards) == set(base.rewards)
    assert all(cfg.rewards[k].weight == base.rewards[k].weight for k in base.rewards)
    assert cfg.rewards["nose_down"].func is base.rewards["nose_down"].func            # the original term
    assert cfg.terminations["anchor_mask"].func is e._a20e_anchor_mask             # onset-based anchor (>= 3 s)
    assert cfg.terminations["launch_w"].func is f._launch_w_term
    assert "teacher" not in cfg.observations                                       # history built in the algorithm
    rl = load_rl_cfg(name)
    a = rl.algorithm
    assert a.launch_bc_weight_key == "launch_w" and a.launch_bc_learning_rate == 1e-5
    assert a.launch_bc_teacher.endswith("rith_robust3/model_1000_jit.pt")
    assert tuple(a.launch_bc_term_dims) == DIMS and a.launch_bc_teacher_history == 12 and a.launch_bc_obs_group == "actor"
    assert a.stand_bc_mask_key == "stand_mask" and a.anchor_action_weights is None
    assert a.learning_rate == 1e-5 and a.actor_freeze_updates == 5
    assert rl.max_iterations == 75 and rl.save_interval == 5 and rl.experiment_name == "mjlab/dhav1w_phase4_arm20f"
