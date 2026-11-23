"""SpeedUnlockCapRestoreAcsShortStance: config deltas against CapRestoreAcs, the
stance time of ``_stride_state``, the two new reward kernels, and a resume of
model_36899."""

from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15"
CRA = P + "SpeedUnlockCapRestoreAcsH12BlendXml-Dhav1w-Phase1"
SS = P + "SpeedUnlockCapRestoreAcsShortStanceH12BlendXml-Dhav1w-Phase1"
NEW_REWARDS = ("leg_pair_clearance_xz", "stance_duration")
CKPT = Path(__file__).resolve().parents[1] / "runs" / "hwsafe_cands" / "model_36899.pt"


def test_short_stance_deltas_only():
    a, b = load_env_cfg(CRA), load_env_cfg(SS)
    assert [k for k in b.rewards if k not in NEW_REWARDS] == list(a.rewards)
    for k, t in a.rewards.items():
        pa, pb = dict(t.params), dict(b.rewards[k].params)
        if k == "stride_stroke_length":
            assert (pa.pop("max_stroke"), pb.pop("max_stroke")) == (0.35, 0.24)
        assert (t.weight, t.func, pa) == (b.rewards[k].weight, b.rewards[k].func, pb), k
    assert b.rewards["stance_duration"].weight == 0.15
    assert b.rewards["leg_pair_clearance_xz"].params["pairs"] == ((0, 2), (1, 3))
    assert list(b.terminations) == [*a.terminations, "self_collision"]
    assert b.terminations["self_collision"].params == {"sensor_name": "self_contact", "force_threshold": 1.0}
    assert not b.terminations["self_collision"].time_out
    assert list(a.events) == list(b.events)
    for k in a.events:
        assert a.events[k].params == b.events[k].params, k
    assert a.scene.entities["robot"].articulation.actuators == b.scene.entities["robot"].articulation.actuators
    for g in ("actor", "critic"):
        assert list(a.observations[g].terms) == list(b.observations[g].terms)
    assert {k: dict(v.params) for k, v in a.curriculum.items()} == {k: dict(v.params) for k, v in b.curriculum.items()}
    assert asdict(a.commands["twist"]) == asdict(b.commands["twist"])
    assert asdict(load_rl_cfg(SS)) == asdict(load_rl_cfg(CRA))
    assert load_runner_cls(SS) is load_runner_cls(CRA)
    assert load_env_cfg(SS, play=True) is not None


def _fake_env(n_legs=4):
    data = SimpleNamespace(
        force_history=torch.zeros(1, n_legs, 4, 3),
        site_pos_w=torch.zeros(1, n_legs, 3),
        root_link_pos_w=torch.zeros(1, 3),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
    )
    sensor = SimpleNamespace(data=data)
    asset = SimpleNamespace(data=data)
    env = SimpleNamespace(scene={"c": sensor, "robot": asset}, step_dt=0.02, common_step_counter=0,
                          episode_length_buf=torch.tensor([5]))
    return env, data, SimpleNamespace(name="robot", site_ids=list(range(n_legs)))


def _run_stride(n_contact, stroke):
    """Leg 0: in the air, then ``n_contact`` steps on the ground sweeping its
    axle back by ``stroke``, then in the air until liftoff; returns the liftoff
    step's _stride_state."""
    env, data, sc = _fake_env()
    seq = [False] * 3 + [True] * n_contact + [False] * 3
    xs = [0.0] * 3 + [0.1 - stroke * i / max(n_contact - 1, 1) for i in range(n_contact)] + [0.0] * 3
    out = None
    for k, (c, x) in enumerate(zip(seq, xs)):
        env.common_step_counter = k + 1
        env.episode_length_buf = torch.tensor([5 + k])
        data.force_history[:] = 0.0
        data.force_history[0, 0, :, 2] = 50.0 if c else 0.0
        data.force_history[0, 1:, :, 2] = 50.0  # other legs always down
        data.site_pos_w[0, 0, 0] = x
        s = xr._stride_state(env, "c", sc)
        if bool(s["liftoff"][0, 0]):
            out = s
    return out


@pytest.mark.parametrize("n_contact", [4, 5, 6, 7])
def test_stance_time_counts_contact_steps(n_contact):
    s = _run_stride(n_contact, 0.22)
    assert s is not None
    assert float(s["stance"][0, 0]) == pytest.approx(0.02 * n_contact)
    assert float(s["stroke"][0, 0]) == pytest.approx(0.22, abs=1e-6)


def test_stance_duration_pays_short_full_strokes(monkeypatch):
    monkeypatch.setattr(xr, "speed_gate", lambda *a, **k: torch.ones(1))
    pays = {}
    for n, stroke in ((6, 0.22), (5, 0.22), (4, 0.22), (5, 0.10)):
        env, data, sc = _fake_env()
        orig = xr._stride_state
        s = _run_stride(n, stroke)
        monkeypatch.setattr(xr, "_stride_state", lambda *a, **k: s)
        pays[(n, stroke)] = float(xr.stance_duration(env, "c", sc, "twist", 0.13, 0.09, 0.20)[0]) * 0.02
        monkeypatch.setattr(xr, "_stride_state", orig)
    assert pays[(6, 0.22)] == pytest.approx(0.25)  # 0.12 s
    assert pays[(5, 0.22)] == pytest.approx(0.75)  # 0.10 s
    assert pays[(4, 0.22)] == pytest.approx(1.0)  # 0.08 s, capped
    assert pays[(5, 0.10)] == 0.0  # short stance without a stroke


def test_xz_clearance_kernel():
    env, data, sc = _fake_env()
    # FL, FR, RL, RR axles; FL-RL 0.15 m apart in x (inside 0.19), FR-RR 0.30 m (clear),
    # and a large lateral offset that must not matter
    data.site_pos_w[0] = torch.tensor([[0.05, 0.2, -0.4], [0.2, -0.2, -0.4], [-0.10, -0.2, -0.4], [-0.1, 0.2, -0.4]])
    v = float(xr.leg_pair_clearance_xz(env, sc, ((0, 2), (1, 3)), 0.19, 0.03)[0])
    assert v == pytest.approx(((0.19 - 0.15) / 0.03) ** 2, rel=1e-5)
    data.site_pos_w[0, 2] = torch.tensor([-0.10, -0.2, -0.25])  # RL lifted 0.15 m: x-z gap 0.212
    assert float(xr.leg_pair_clearance_xz(env, sc, ((0, 2), (1, 3)), 0.19, 0.03)[0]) == 0.0


def test_resume_36899(tmp_path):
    if not CKPT.exists():
        pytest.skip(f"{CKPT.name} not in runs/")
    cfg = load_env_cfg(SS)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(SS)
    agent.num_steps_per_env, agent.logger = 4, "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = load_runner_cls(SS)(env, asdict(agent), str(tmp_path), "cpu")
    runner.load(str(CKPT))
    assert runner.current_learning_iteration == 36899
    runner.learn(num_learning_iterations=1)
    rm = env.unwrapped.reward_manager
    assert {"stance_duration", "leg_pair_clearance_xz"} <= set(rm.active_terms)
    env.close()
