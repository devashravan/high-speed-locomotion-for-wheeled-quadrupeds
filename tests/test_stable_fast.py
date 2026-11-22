"""SprintTrotStrideLegClearFlyTrotRsiStableFast: config deltas vs Rsi, the
per-episode actuator latency and its curriculum, payload corners, the new reward
terms' signs, and a resume of an Rsi checkpoint."""

import dataclasses
import tempfile
from dataclasses import asdict

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_h12_env_cfg as sf,
)
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums, rewards as xr

RSI = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiH12BlendXml-Dhav1w-Phase1"
SF = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastH12BlendXml-Dhav1w-Phase1"
DELAY = {"delay_min_lag", "delay_max_lag", "delay_hold_prob", "delay_update_period"}


def _acts(cfg):
    return cfg.scene.entities["robot"].articulation.actuators


def test_config_changes_only_rewards_events_curricula_and_delay():
    base, new = load_env_cfg(RSI), load_env_cfg(SF)
    # actor contract
    assert list(new.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert new.observations["actor"].history_length == base.observations["actor"].history_length
    assert new.decimation == base.decimation and new.sim.mujoco.timestep == base.sim.mujoco.timestep
    # actuators: only the delay fields differ
    for a, b in zip(_acts(base), _acts(new), strict=True):
        da, db = dataclasses.asdict(a), dataclasses.asdict(b)
        assert {k for k in da if da[k] != db[k]} <= DELAY
        assert b.delay_max_lag == sf.LAG_CAPACITY and b.delay_hold_prob == 1.0
    # the parent's cfg objects are not mutated
    assert load_env_cfg(RSI).scene.entities["robot"].articulation.actuators[0].delay_hold_prob == 0.0
    assert set(new.rewards) - set(base.rewards) == {"roll_attitude", "accel_pitch"}
    assert new.rewards["stance_width"].params["min_half_width"] == sf.STANCE_MIN_HALF_WIDTH
    assert new.events["payload"].params["corner_frac"] == sf.PAYLOAD_CORNER_FRAC
    assert "actuator_latency" in new.events and "latency_levels" in new.curriculum
    assert new.curriculum["tracking_weights"].params["gain"] == sf.TRACKING_GAIN
    assert set(new.rewards["leg_torque_soft_limit"].params["relax_terrains"]) >= {"flat", "blocks", "uneven"}
    assert load_rl_cfg(SF) == load_rl_cfg(RSI)  # same network and PPO


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(SF)
    cfg.scene.num_envs = 64
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()  # as the rsl-rl wrapper does before the first rollout
    yield e
    e.close()


def _lags(env):
    return [a._delay_buffer.current_lags.clone() for a in env.scene["robot"].actuators if a.has_delay]


def test_every_actuator_gets_one_held_lag_per_episode(env):
    lags = _lags(env)
    assert len(lags) == len(env.scene["robot"].actuators)  # wheels delayed too
    for lg in lags[1:]:
        assert torch.equal(lg, lags[0])  # one command channel
    assert int(lags[0].min()) >= sf.LAG_MIN and int(lags[0].max()) <= sf.LAG_START
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
    for _ in range(5):
        env.step(act)
    after = _lags(env)
    still = env.episode_length_buf > 0  # not reset in between
    assert torch.equal(after[0][still], lags[0][still])  # held, not resampled per step


def test_latency_curriculum_raises_the_ceiling_and_reset_uses_it(env):
    c0 = env.common_step_counter
    curriculums.latency_levels(env, None, sf.LAG_START, sf.LAG_FINAL, 10)
    for _ in range(100):  # steps of one level each (a bigger jump is read as a --resume restore)
        env.common_step_counter += 10
        out = curriculums.latency_levels(env, None, sf.LAG_START, sf.LAG_FINAL, 10)
    assert int(out["max_lag"]) == sf.LAG_FINAL and abs(float(out["max_ms"]) - sf.LAG_FINAL * 5.0) < 1e-6
    env.common_step_counter = c0
    ids = torch.arange(env.num_envs)
    env.event_manager.apply(mode="reset", env_ids=ids, global_env_step_count=env.common_step_counter)
    lg = _lags(env)[0]
    assert int(lg.max()) > sf.LAG_START and int(lg.max()) <= sf.LAG_FINAL


def test_payload_corners(env):
    func = env.event_manager.get_term_cfg("payload").func
    p = dict(env.event_manager.get_term_cfg("payload").params, corner_frac=1.0, zero_frac=0.0)
    func(env, torch.arange(env.num_envs), **p)
    d = func.com_shift
    carry = func.payload_kg > 0
    assert carry.any()
    assert torch.allclose(d[carry, 0].abs(), torch.full_like(d[carry, 0], 0.07))
    assert torch.allclose(d[carry, 1].abs(), torch.full_like(d[carry, 1], 0.07))
    assert torch.allclose(d[carry, 2], torch.full_like(d[carry, 2], 0.14))


def test_new_reward_terms(env):
    a = env.scene["robot"]
    g = a.data.projected_gravity_b
    assert torch.allclose(xr.roll_sin2(env), g[:, 1] ** 2)
    cmd = env.command_manager.get_command("twist")
    saved = cmd.clone()
    cmd[:, 0] = a.data.root_link_lin_vel_b[:, 0]  # no lag -> nothing charged
    assert torch.all(xr.accel_pitch(env, "twist") == 0.0)
    cmd[:, 0] = a.data.root_link_lin_vel_b[:, 0] + 5.0  # far behind: gate 1
    r = xr.accel_pitch(env, "twist", band_rad=0.0)
    pitch = torch.asin(g[:, 0].clamp(-1, 1))
    assert torch.allclose(r, pitch ** 2, atol=1e-6)
    cmd.copy_(saved)


def test_an_rsi_checkpoint_resumes_onto_stable_fast(tmp_path):
    def runner(task, d):
        cfg = load_env_cfg(task)
        cfg.scene.num_envs = 4
        agent = load_rl_cfg(task)
        agent.num_steps_per_env, agent.logger = 4, "tensorboard"
        e = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
        return load_runner_cls(task)(e, asdict(agent), str(d), "cpu")

    r0 = runner(RSI, tmp_path / "rsi")
    r0.current_learning_iteration = 39300
    r0.save(str(tmp_path / "rsi" / "model_39300.pt"))
    r0.env.close()
    r1 = runner(SF, tmp_path / "sf")
    r1.load(str(tmp_path / "rsi" / "model_39300.pt"))
    assert r1.current_learning_iteration == 39300
    r1.learn(num_learning_iterations=1)
    r1.env.close()
