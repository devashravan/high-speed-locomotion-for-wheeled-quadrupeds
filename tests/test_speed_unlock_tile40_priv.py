"""SpeedUnlockTile40Priv: only the critic changes vs SpeedUnlockTile40 (414 -> 432
inputs), the privileged terms read the randomised model and the applied wrench,
a run starts from scratch and learns, and a Tile40 checkpoint is refused."""

from dataclasses import asdict

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_tile40_priv_h12_env_cfg as priv,
)

BASE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40ScratchH12BlendXml-Dhav1w-Phase1"
NEW = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivScratchH12BlendXml-Dhav1w-Phase1"


def test_only_the_critic_changes():
    base, new = load_env_cfg(BASE), load_env_cfg(NEW)
    assert asdict(new.observations["actor"]) == asdict(base.observations["actor"])
    bc, nc = list(base.observations["critic"].terms), list(new.observations["critic"].terms)
    assert nc == bc + list(priv.CRITIC_PRIVILEGED)
    assert asdict(new.scene.entities["robot"]) == asdict(base.scene.entities["robot"])
    assert {k: asdict(v) for k, v in new.actions.items()} == {k: asdict(v) for k, v in base.actions.items()}
    assert set(new.rewards) == set(base.rewards) and set(new.events) == set(base.events)
    assert set(new.curriculum) == set(base.curriculum)
    assert new.episode_length_s == base.episode_length_s
    assert new.scene.terrain.terrain_generator.size == base.scene.terrain.terrain_generator.size
    assert load_rl_cfg(NEW) == load_rl_cfg(BASE)
    # parent not mutated; play builds too
    assert list(load_env_cfg(BASE).observations["critic"].terms) == bc
    assert "payload" in load_env_cfg(NEW, play=True).observations["critic"].terms


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(NEW)
    cfg.scene.num_envs = 32
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _term(env, name):
    om = env.observation_manager
    names = om.active_terms["critic"]
    dims = [int(torch.tensor(d).prod()) for d in om.group_obs_term_dim["critic"]]
    start = sum(dims[: names.index(name)])
    obs = om.compute_group("critic")  # compute() returns the obs cached at the last step
    return obs[:, start:start + dims[names.index(name)]]


def test_critic_size_and_terms(env):
    om = env.observation_manager
    assert om.group_obs_dim["critic"] == (432,)
    payload, friction, wrench = (_term(env, n) for n in priv.CRITIC_PRIVILEGED)
    assert payload.shape == (env.num_envs, 8) and friction.shape == (env.num_envs, 4) and wrench.shape == (env.num_envs, 6)
    assert torch.isfinite(payload).all() and torch.isfinite(friction).all()
    # randomised per env: payload mass and wheel friction differ across the fleet
    assert payload[:, 0].std() > 0 and friction.std() > 0
    assert (friction > 0).all()
    # an applied wrench shows up (base frame; norms 300 N, 1.5 N m)
    robot = env.scene["robot"]
    base = robot.body_names.index("base")
    f = torch.zeros(env.num_envs, 1, 3)
    t = torch.zeros(env.num_envs, 1, 3)
    f[:, 0, 2] = 150.0  # world z: the body's z up to its tilt
    t[:, 0, 2] = 0.75
    robot.write_external_wrench_to_sim(f, t, body_ids=[base])
    w = _term(env, "external_wrench")
    assert torch.allclose(w[:, :3].norm(dim=1), torch.full((env.num_envs,), 0.5), atol=1e-4)
    assert torch.allclose(w[:, 3:].norm(dim=1), torch.full((env.num_envs,), 0.5), atol=1e-4)


def _runner(task, d):
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(task)
    agent.num_steps_per_env, agent.logger = 4, "tensorboard"
    e = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    return load_runner_cls(task)(e, asdict(agent), str(d), "cpu")


def test_scratch_learns_and_a_tile40_checkpoint_is_refused(tmp_path):
    r0 = _runner(BASE, tmp_path / "a")
    r0.save(str(tmp_path / "a" / "model_0.pt"))
    actor0 = {k: v.shape for k, v in r0.alg.actor.state_dict().items()}
    r0.env.close()
    r1 = _runner(NEW, tmp_path / "b")
    assert {k: v.shape for k, v in r1.alg.actor.state_dict().items()} == actor0  # same actor network
    with pytest.raises(RuntimeError):
        r1.load(str(tmp_path / "a" / "model_0.pt"))
    r1.learn(num_learning_iterations=2)
    r1.env.close()
