"""SpeedUnlockAcs: SpeedUnlock plus adaptive command scheduling on half of the
sprint lane. Config delta, the ACS command window and resample time, fresh
episodes from rest, and a resume of model_36899."""

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_stable_fast_no_ref_lat15_speed_unlock_acs_h12_env_cfg as acs_cfg,
)

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrot"
SU = P + "RsiStableFastNoRefLat15SpeedUnlockH12BlendXml-Dhav1w-Phase1"
ACS = P + "RsiStableFastNoRefLat15SpeedUnlockAcsH12BlendXml-Dhav1w-Phase1"
CKPT = Path(__file__).resolve().parents[1] / "runs" / "hwsafe_cands" / "model_36899.pt"
ACS_FIELDS = {"sprint_acs_frac", "acs_delta", "acs_resample_s"}


def test_only_the_twist_acs_fields_change():
    base, new = load_env_cfg(SU), load_env_cfg(ACS)
    tb, tn = asdict(base.commands["twist"]), asdict(new.commands["twist"])
    assert {k for k in tb if tb[k] != tn[k]} <= ACS_FIELDS
    assert (tn["sprint_acs_frac"], tn["acs_delta"], tn["acs_resample_s"]) == (0.5, 1.0, 2.0)
    assert tb["sprint_acs_frac"] == 0.0  # SpeedUnlock untouched
    for k in base.commands:
        if k != "twist":
            assert asdict(new.commands[k]) == asdict(base.commands[k]), k
    assert list(new.rewards) == list(base.rewards)
    for k, t in new.rewards.items():
        assert (t.weight, t.params) == (base.rewards[k].weight, base.rewards[k].params), k
    assert list(new.events) == list(base.events) and list(new.curriculum) == list(base.curriculum)
    assert new.scene.entities["robot"].articulation.actuators == base.scene.entities["robot"].articulation.actuators
    assert list(new.observations["actor"].terms) == list(base.observations["actor"].terms)
    assert asdict(load_rl_cfg(ACS)) == asdict(load_rl_cfg(SU))
    assert load_runner_cls(ACS) is load_runner_cls(SU)


@pytest.fixture(scope="module")
def env():
    cfg = load_env_cfg(ACS)
    cfg.scene.num_envs = 256
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def _resample_at(env, monkeypatch, vx, counter):
    robot = env.scene["robot"]
    v = torch.zeros(env.num_envs, 3)
    v[:, 0] = vx
    monkeypatch.setattr(type(robot.data), "root_link_lin_vel_b", property(lambda self: v))
    term = env.command_manager.get_term("twist")
    term.cfg.ranges.lin_vel_x = (-1.0, 6.0)  # sprint top: min(6 + 1, 7.5) = 7
    ids = torch.arange(env.num_envs)
    term.command_counter[ids] = counter
    torch.manual_seed(0)
    term._resample(ids)
    cap = term.terrain_speed_cap(ids)
    cap = torch.full((env.num_envs,), float("inf")) if cap is None else cap
    return term, cap


def test_acs_command_follows_the_current_speed(env, monkeypatch):
    term, cap = _resample_at(env, monkeypatch, vx=5.0, counter=3)
    acs, sprint = term.is_acs_env, term.is_sprint_env
    assert acs.any() and torch.all(sprint[acs])  # a subset of the sprint lane
    share = acs.sum().item() / max(sprint.sum().item(), 1)
    assert 0.3 < share < 0.7
    vx = term.vel_command_b[acs, 0]
    lo = torch.minimum(torch.full_like(vx, 4.0), cap[acs])
    hi = torch.minimum(torch.full_like(vx, 6.0), cap[acs])
    assert torch.all(vx >= lo - 1e-5) and torch.all(vx <= hi + 1e-5)
    flat = acs & torch.isinf(cap)
    assert flat.any() and float(term.vel_command_b[flat, 0].std()) > 0.2  # spread over the window
    # ACS envs resample after 2 s, the rest of the lane after 4.5 s
    assert torch.allclose(term.time_left[acs], torch.full_like(term.time_left[acs], acs_cfg.ACS_RESAMPLE_S))
    other = sprint & ~acs
    assert other.any() and torch.allclose(term.time_left[other], torch.full_like(term.time_left[other], 4.5))
    # the other half keeps the step commands U[3.5, 7]
    assert float(term.vel_command_b[other & torch.isinf(cap), 0].min()) >= 3.5 - 1e-5


def test_fresh_episode_starts_from_rest(env, monkeypatch):
    term, cap = _resample_at(env, monkeypatch, vx=5.0, counter=0)
    vx = term.vel_command_b[term.is_acs_env, 0]
    assert term.is_acs_env.any() and torch.all(vx >= 0.0) and torch.all(vx <= 1.0 + 1e-5)


def test_top_of_the_lane_clips_acs(env, monkeypatch):
    term, cap = _resample_at(env, monkeypatch, vx=6.8, counter=3)
    vx = term.vel_command_b[term.is_acs_env, 0]
    assert torch.all(vx <= 7.0 + 1e-5)


@pytest.mark.skipif(not CKPT.exists(), reason="model_36899 not in runs/")
def test_36899_resumes_onto_acs(tmp_path):
    cfg = load_env_cfg(ACS)
    cfg.scene.num_envs = 4
    agent = load_rl_cfg(ACS)
    agent.num_steps_per_env, agent.logger = 4, "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)
    runner = load_runner_cls(ACS)(env, asdict(agent), str(tmp_path), "cpu")
    runner.load(str(CKPT))
    assert runner.current_learning_iteration == 36899
    runner.learn(num_learning_iterations=1)
    env.close()
