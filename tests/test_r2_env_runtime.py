"""rl_ownfast r2a on a real (small) env: the stance gate engages after 0.25 s of zero command and blends in, the
stance rewards act only on stance rows (pose only on flat unloaded ones), the low-speed tracking reward only on settled
straight low-speed rows, the trainer's per-output release hits the right rows, and the termination statistics log.
Run: env -u PYTHONPATH PYTHONPATH=$PWD python -m pytest tests/test_r2_env_runtime.py -q"""
from __future__ import annotations

import warnings

import pytest
import torch

N = 128


@pytest.fixture(scope="module")
def r2_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r2_env_cfg as r2

    cfg = r2.r2a_env_cfg(play=False)
    cfg.seed = 7
    cfg.scene.num_envs = N
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def _set_cmd(env, ids, vx, vy=0.0, wz=0.0):
    tw = env.command_manager.get_term("twist")
    tw.vel_command_b[ids, 0] = vx
    tw.vel_command_b[ids, 1] = vy
    tw.vel_command_b[ids, 2] = wz
    tw.time_left[ids] = 100.0


def test_stance_gate_and_rewards(r2_env):
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_r2_env_cfg as r2
    env = r2_env
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
    half = env.num_envs // 2
    a, b = torch.arange(half, device=env.device), torch.arange(half, env.num_envs, device=env.device)
    _set_cmd(env, a, 0.0)
    _set_cmd(env, b, 0.5)
    for _ in range(3):
        env.step(act)
        _set_cmd(env, a, 0.0)
        _set_cmd(env, b, 0.5)
    st = env._xt_r2
    old = env.episode_length_buf > 1
    assert torch.all(st["stance"][b] == 0)
    # a zero command for 0.06 s is not yet a stance (unless the episode spawned standing)
    st["zt"][a] = 0.0
    for _ in range(10):                                       # 0.2 s
        env.step(act)
        _set_cmd(env, a, 0.0)
        _set_cmd(env, b, 0.5)
    young = a[(env.episode_length_buf[a] > 12) & ~env._xt_r1_stop["active"][a]]
    assert bool(young.numel()) and torch.all(st["stance"][young] == 0)
    for _ in range(40):                                       # 0.8 s more: past 0.25 s + 0.5 s blend
        env.step(act)
        _set_cmd(env, a, 0.0)
        _set_cmd(env, b, 0.5)
    ok = a[(env.episode_length_buf[a] > 50) & ~env._xt_r1_stop["active"][a]]
    assert bool(ok.numel()) and torch.all(st["stance"][ok] > 0.99)
    f = env.extras["r1_feat"]
    assert torch.allclose(f[:, 3], st["stance"])
    pose = r2._r2_stance_pose(env)
    assert torch.all(pose[b] == 0)
    flat_unl = st["flat"] & ~st["loaded"]
    assert torch.all(pose[ok[~flat_unl[ok]]] == 0)
    assert bool((pose[ok[flat_unl[ok]]] > 0).all())
    track = r2._r2_track_low(env)
    assert torch.all(track[a] == 0)
    settled = b[(st["since_cmd"][b] >= 1.0) & ~env._xt_r1_stop["active"][b]]
    assert bool(settled.numel()) and bool((track[settled] != 0).any())
    assert torch.isfinite(track).all() and torch.isfinite(pose).all()
    stats = r2._r2_stats(env, None)
    assert "term_time_out_stance" in stats and "low_abs_err" in stats


def test_trainer_release_rows():
    """R2BCPPO._r1_weights on synthetic rows: legs released on flat unloaded stance rows, wheels on clean low-speed rows."""
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl import r2_bc
    from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH

    class Fake(r2_bc.R2BCPPO):
        def __init__(self):            # no PPO machinery: only the weight rules are tested
            self._r1_w_band, self._r1_relax, self._r1_relax_man, self._r1_ramp = 1.0, 0.35, 0.2, 30.0
            self._r1_stand = "wheels"
            self._r2_stance_leg_w, self._r2_low_wheel_w, self._r2_low = 0.1, 0.1, (0.2, 2.0)
            self._updates_done, self._actor_freeze = 100, 10

        def _ramp(self):
            return 1.0

    import xterra_loco.mjlab.rl.r1_bc as r1b

    def fake_d2(self, obs):
        n = obs["actor"].shape[0]
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        cx = a[:, 3 * (h - 1)]
        stand = cx.abs() < 0.05
        sets = {"stand": stand, "sprint": cx >= 5.5, "turn": torch.zeros(n, dtype=torch.bool),
                "free": ~stand, "rest": torch.zeros(n, dtype=torch.bool)}
        return torch.full((n,), 0.2), torch.ones(n, 16), sets

    orig = r1b.TrackBCPPO._d2_target
    r1b.TrackBCPPO._d2_target = fake_d2
    try:
        h = 6
        a = torch.zeros(4, ONE_STEP_WIDTH * h)
        a[:, 3 * (h - 1)] = torch.tensor([0.0, 0.0, 1.0, 1.0])
        feat = torch.tensor([[0, 0, 0, 1.0], [0, 1, 0, 1.0], [0, 0, 0, 0.0], [1, 0, 0, 0.0]])
        obs = TensorDict({"actor": a, "xt_r1": feat}, batch_size=[4])
        W, tgt, sets = Fake()._r1_weights(obs)
    finally:
        r1b.TrackBCPPO._d2_target = orig
    legs, wheels = r2_bc.LEGS, r1b.WHEELS
    assert torch.allclose(W[0, legs], torch.tensor(0.1)) and torch.allclose(tgt[0, wheels], torch.tensor(0.0))
    assert torch.all(W[1, legs] >= 0.2 - 1e-6)                # loaded stance: legs keep their hold
    assert torch.allclose(W[2, wheels], torch.tensor(0.1)) and torch.all(W[2, legs] == 1.0)   # clean low-speed row
    assert torch.all(W[3, wheels] > 0.1)                       # obstacle low-speed row: wheels not released
