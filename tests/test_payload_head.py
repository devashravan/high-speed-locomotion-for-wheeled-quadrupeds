"""Run 1 (20 Nov): payload head on the velocity-estimator actor.

Configs (Robust3 + the payload label only), the payload label, the model
(separate payload estimator, loss, mirror sign, export) and the warm-start
converter (``scripts/mjlab/add_payload_head.py``: same actions as the donor)."""

import dataclasses
import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.config import (
    AnchoredCaTPayloadEstimatorPpoCfg,
    PayloadEstimatorModelCfg,
)
from xterra_loco.mjlab.rl.payload_estimator import PayloadEstimatorMLPModel
from xterra_loco.mjlab.rl.velocity_estimator import VelocityEstimatorMLPModel
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust3_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust3_payload_head_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint10_robust_rl_cfg import (
    dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xobs

_CONVERTER = Path(__file__).resolve().parents[1] / "scripts" / "mjlab" / "add_payload_head.py"
OBS_DIM = 720  # 12 frames x 60


def _r(x) -> str:
    """repr without memory addresses (configs hold freshly built callables)."""
    return re.sub(r" at 0x[0-9a-f]+", "", repr(x))


def _converter():
    spec = importlib.util.spec_from_file_location("add_payload_head", _CONVERTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _model(cls, mirror=True, hidden=(64, 32, 16), est_hidden=(32, 16)):
    return cls(TensorDict({"actor": torch.zeros(1, OBS_DIM)}, batch_size=[1]), {"actor": ["actor"]}, "actor", 16,
               hidden_dims=hidden, estimator_hidden_dims=est_hidden, mirror=mirror,
               distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar",
                                 "std_range": (1e-6, 1.0)}).eval()


# ------------------------------------------------------------------ configs


def test_env_cfg_adds_only_the_payload_label():
    for play in (False, True):
        base = dhav1w_highspeed_stride3_gait_sprint10_robust3_env_cfg(play=play)
        cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_env_cfg(play=play)
        assert list(cfg.observations["estimator_target"].terms) == ["base_lin_vel", "payload"]
        t = cfg.observations["estimator_target"].terms["payload"]
        assert t.func is xobs.payload_estimator_label and t.params == {"mass_norm": 10.0, "com_norm": 0.07}
        for g in base.observations:
            if g != "estimator_target":
                assert _r(cfg.observations[g]) == _r(base.observations[g]), g
        for part in ("rewards", "events", "terminations", "curriculum", "commands", "actions", "scene"):
            assert _r(getattr(cfg, part)) == _r(getattr(base, part)), part


def test_rl_cfg_changes_only_the_model_and_algorithm_class():
    base = dhav1w_highspeed_stride3_gait_sprint10_robust3_ppo_runner_cfg()
    cfg = dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head_ppo_runner_cfg()
    assert type(cfg.actor) is PayloadEstimatorModelCfg and cfg.actor.payload_dim == 3
    assert type(cfg.algorithm) is AnchoredCaTPayloadEstimatorPpoCfg
    skip = {"class_name", "payload_dim"}
    for f in dataclasses.fields(base.actor):
        if f.name not in skip:
            assert getattr(cfg.actor, f.name) == getattr(base.actor, f.name), f.name
    for f in dataclasses.fields(base.algorithm):
        if f.name != "class_name":
            assert getattr(cfg.algorithm, f.name) == getattr(base.algorithm, f.name), f.name
    assert repr(cfg.critic) == repr(base.critic)
    assert (cfg.max_iterations, cfg.seed) == (1000, base.seed)
    assert cfg.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust3_payload_head"
    assert base.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust3"  # base untouched


# ------------------------------------------------------------------ label


def test_payload_estimator_label():
    env = SimpleNamespace(num_envs=2, device="cpu",
                          _xt_payload_kg=torch.tensor([10.0, 5.0]),
                          _xt_payload_shift=torch.tensor([[0.07, -0.07, 0.14], [0.0, 0.035, 0.0]]))
    out = xobs.payload_estimator_label(env)
    assert torch.allclose(out, torch.tensor([[1.0, 1.0, -1.0], [0.5, 0.0, 0.5]]))


# ------------------------------------------------------------------ model


def test_model_shapes_loss_and_mirror_sign():
    torch.manual_seed(0)
    m = _model(PayloadEstimatorMLPModel)
    assert m.mlp[0].in_features == OBS_DIM + 6
    x = torch.randn(8, OBS_DIM)
    assert m.estimate(x).shape == (8, 6)
    obs = TensorDict({"actor": x, "estimator_target": torch.randn(8, 6)}, batch_size=[8])
    loss = m.estimator_loss(obs)
    loss.backward()
    assert m.estimator.payload[0].weight.grad is not None and m.estimator.vel[0].weight.grad is not None
    parts = m.pop_estimator_parts()
    assert set(parts) == {"estimator_vel_mse", "estimator_payload_mse"}
    assert abs(parts["estimator_vel_mse"] + parts["estimator_payload_mse"] - float(loss.detach())) < 1e-5
    assert m.pop_estimator_parts() == {"estimator_vel_mse": 0.0, "estimator_payload_mse": 0.0}
    assert m.estimator_target_sign.tolist() == [1.0, -1.0, 1.0, 1.0, 1.0, -1.0]
    with pytest.raises(RuntimeError):
        m.estimator_loss(TensorDict({"actor": x, "estimator_target": torch.randn(8, 3)}, batch_size=[8]))


def test_payload_loss_does_not_reach_the_velocity_estimator():
    torch.manual_seed(0)
    m = _model(PayloadEstimatorMLPModel)
    x = torch.randn(8, OBS_DIM)
    t = torch.cat([m.estimate(x)[:, :3].detach(), torch.randn(8, 3)], -1)  # velocity part exact
    m.estimator_loss(TensorDict({"actor": x, "estimator_target": t}, batch_size=[8])).backward()
    # Velocity error is not exactly zero in the mirrored branch, so compare against the
    # same model trained on the velocity target only: the velocity gradients match.
    g_vel = [p.grad.clone() for p in m.estimator.vel.parameters()]
    m.zero_grad()
    t2 = t.clone()
    t2[:, 3:] = m.estimate(x)[:, 3:].detach()  # payload part exact in the plain branch
    loss_vel_only = (m.estimate(x)[:, :3] - t[:, :3]).pow(2)
    x_m = x.index_select(-1, m.mirror_obs_idx) * m.mirror_obs_sgn
    loss_vel_only = 0.5 * (loss_vel_only + (m.estimate(x_m)[:, :3] - t[:, :3] * m.estimator_target_sign[:3]).pow(2))
    loss_vel_only.mean().backward()
    for a, b in zip(g_vel, [p.grad for p in m.estimator.vel.parameters()]):
        assert torch.allclose(a, b, atol=1e-6)


def test_jit_export_matches_the_model():
    torch.manual_seed(0)
    m = _model(PayloadEstimatorMLPModel)
    j = torch.jit.script(m.as_jit()).eval()
    x = torch.randn(16, OBS_DIM)
    with torch.no_grad():
        assert torch.allclose(j(x), m(TensorDict({"actor": x}, batch_size=[16])), atol=1e-5)


# ------------------------------------------------------------------ converter


def test_converter_keeps_the_policy_and_detects_a_change():
    conv = _converter()
    torch.manual_seed(0)
    src = _model(VelocityEstimatorMLPModel)
    with torch.no_grad():  # a non-trivial donor
        for p in src.parameters():
            p.add_(0.1 * torch.randn_like(p))
    old_sd = src.state_dict()
    new_sd = conv.convert(old_sd, seed=0)
    assert new_sd["mlp.0.weight"].shape == (64, OBS_DIM + 6)
    assert torch.equal(new_sd["mlp.0.weight"][:, OBS_DIM + 3:], torch.zeros(64, 3))
    assert torch.equal(new_sd["estimator.vel.0.weight"], old_sd["estimator.0.weight"])
    assert new_sd["estimator.payload.4.weight"].shape == (3, 16)
    assert conv.check(old_sd, new_sd, mirror=True) < 1e-5
    bad = dict(new_sd)
    bad["mlp.0.weight"] = bad["mlp.0.weight"].clone()
    bad["mlp.0.weight"][:, -1] = 1.0  # the policy now reads the payload estimate
    assert conv.check(old_sd, bad, mirror=True) > 1e-3
    with pytest.raises(SystemExit):
        conv.convert(new_sd)  # already converted
