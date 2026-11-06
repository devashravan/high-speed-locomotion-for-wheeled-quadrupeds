import copy
import dataclasses
import sys
from pathlib import Path

import pytest
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_teacher_init import widen_actor_state_dict, widen_critic_state_dict  # noqa: E402

from xterra_loco.mjlab.rl.estimator import EstimatorMLPModel  # noqa: E402
from xterra_loco.mjlab.rl.teacher import TeacherMLPModel  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.rl_cfg import (  # noqa: E402
    Dhav1wTeacherRunner,
    dhav1w_phase3_ppo_runner_cfg,
    dhav1w_phase3_teacher_ppo_runner_cfg,
)

DONOR = Path("runs/p3_s5b/model_9799.pt")


def test_widen_pads_first_layer_only():
    sd = {"mlp.0.weight": torch.randn(64, 363), "mlp.0.bias": torch.zeros(64), "mlp.2.weight": torch.randn(16, 64),
          "estimator.0.weight": torch.randn(4, 4), "wheel_ff_alpha": torch.zeros(()),
          "distribution.std_param": torch.ones(16)}
    out = widen_actor_state_dict(sd)
    assert out["mlp.0.weight"].shape == (64, 377) and torch.equal(out["mlp.0.weight"][:, :363], sd["mlp.0.weight"])
    assert out["mlp.0.weight"][:, 363:].abs().sum() == 0
    assert "estimator.0.weight" not in out and "wheel_ff_alpha" not in out
    assert torch.equal(out["distribution.std_param"], sd["distribution.std_param"])
    assert torch.equal(out["mlp.2.weight"], sd["mlp.2.weight"])


def test_widen_critic_pads_ten_clock_columns():
    sd = {"mlp.0.weight": torch.randn(32, 414), "mlp.0.bias": torch.zeros(32), "mlp.2.weight": torch.randn(1, 32)}
    out = widen_critic_state_dict(sd)
    assert out["mlp.0.weight"].shape == (32, 424) and torch.equal(out["mlp.0.weight"][:, :414], sd["mlp.0.weight"])
    assert out["mlp.0.weight"][:, 414:].abs().sum() == 0
    assert torch.equal(out["mlp.2.weight"], sd["mlp.2.weight"])
    with pytest.raises(ValueError):
        widen_critic_state_dict({"mlp.0.weight": torch.randn(8, 400)})


def test_widen_rejects_unexpected_width():
    with pytest.raises(ValueError):
        widen_actor_state_dict({"mlp.0.weight": torch.randn(8, 360)})


@pytest.mark.skipif(not DONOR.exists(), reason="donor checkpoint absent")
def test_widened_teacher_reproduces_9799_action():
    sd = torch.load(DONOR, map_location="cpu", weights_only=False)["actor_state_dict"]
    a_cfg = dataclasses.asdict(dhav1w_phase3_ppo_runner_cfg(5).actor)
    a_cfg.pop("class_name")
    a_cfg["mirror"] = False  # exact check: the mirror branch would differ by the estimator's non-equivariance
    a_obs = TensorDict({"actor": torch.randn(4, 360)}, batch_size=[4])
    actor = EstimatorMLPModel(a_obs, {"actor": ["actor"]}, "actor", 16, **copy.deepcopy(a_cfg))
    actor.load_state_dict(sd, strict=True)
    t_cfg = {k: copy.deepcopy(a_cfg[k]) for k in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")}
    x = a_obs["actor"]
    t_obs = TensorDict({"teacher": torch.cat([x, actor.estimate(x), torch.zeros(4, 14)], -1)}, batch_size=[4])
    teacher = TeacherMLPModel(t_obs, {"actor": ["teacher"]}, "actor", 16, mirror=False, **t_cfg)
    teacher.load_state_dict(widen_actor_state_dict(sd), strict=True)
    assert torch.allclose(teacher(t_obs), actor(a_obs), atol=1e-5)


def test_teacher_runner_cfg_shape():
    cfg = dhav1w_phase3_teacher_ppo_runner_cfg()
    d = dataclasses.asdict(cfg)
    assert d["obs_groups"] == {"actor": ("teacher",), "critic": ("teacher_critic",)}
    assert "teacher:TeacherMLPModel" in d["actor"]["class_name"] and d["algorithm"]["class_name"] == "PPO"
    assert d["actor"]["mirror"] is True
    base = dataclasses.asdict(dhav1w_phase3_ppo_runner_cfg(5))
    assert d["actor"]["hidden_dims"] == base["actor"]["hidden_dims"]
    assert d["actor"]["distribution_cfg"] == base["actor"]["distribution_cfg"]
    assert d["algorithm"]["entropy_coef"] == 0.003
    assert d["experiment_name"] == "mjlab/dhav1w_phase3_teacher"
    assert issubclass(Dhav1wTeacherRunner, type(cfg).__mro__[0]) is False  # runner is a class, cfg a dataclass


def test_teacher_task_registered():
    import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers)
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

    env_cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher")
    assert "teacher" in env_cfg.observations and "gait_clock" in env_cfg.commands
    assert "teacher:TeacherMLPModel" in load_rl_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Teacher").actor.class_name
