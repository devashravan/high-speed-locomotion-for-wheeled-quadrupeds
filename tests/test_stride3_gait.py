"""Fast checks for the highspeed_stride3_gait pieces (no env build, CPU only).

    python -m pytest tests/test_stride3_gait.py -q
"""

from __future__ import annotations

import types

import torch
from tensordict import TensorDict

from xterra_loco.mjlab.rl.velocity_estimator import VelocityEstimatorMLPModel, mirror_maps
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

R_WHEEL = 0.086


class _Contact:
    def __init__(self, env):
        self.env = env
        self.data = types.SimpleNamespace(current_air_time=None, current_contact_time=None,
                                          last_air_time=None)

    def compute_first_contact(self, dt):
        return self.env._first


class _Height:
    def __init__(self):
        self.data = types.SimpleNamespace(heights=None)


class _Cmd:
    def __init__(self, env):
        self.env = env

    def get_command(self, name):
        return self.env._cmd


def _env(n=2):
    env = types.SimpleNamespace(num_envs=n, step_dt=0.02, common_step_counter=0,
                                episode_length_buf=torch.full((n,), 10))
    env.scene = {"contact": _Contact(env), "patch": _Height()}
    env.command_manager = _Cmd(env)
    env._cmd = torch.tensor([[5.0, 0.0, 0.0]] * n)   # speed gate 1
    return env


def _step(env, air, clearance, first, last_air=0.2):
    """One policy step: air [B,4] (s), clearance [B,4] (m), first [B,4] bool,
    last_air: duration of the air phase that ended (contact sensor's last_air_time)."""
    env.common_step_counter += 1
    env.scene["contact"].data.current_air_time = torch.as_tensor(air, dtype=torch.float32)
    env.scene["contact"].data.last_air_time = torch.full_like(env.scene["contact"].data.current_air_time, last_air)
    # patch heights [B, 4 frames, 9 rays]: axle height above each ray's ground
    h = torch.as_tensor(clearance, dtype=torch.float32) + R_WHEEL
    env.scene["patch"].data.heights = h.unsqueeze(-1).repeat(1, 1, 9)
    env._first = torch.as_tensor(first, dtype=torch.bool)


_P = {"sensor_name": "contact", "height_sensor_name": "patch"}


def test_swing_clearance_pays_the_peak_at_touchdown_and_saturates():
    env = _env(1)
    z4 = [[0.0] * 4]
    no = [[False] * 4]
    # FL swings: 2 cm, 6 cm, 3 cm, then lands; the others stay down.
    for c in (0.02, 0.06, 0.03):
        _step(env, [[0.1, 0, 0, 0]], [[c, 0, 0, 0]], no)
        assert xr.swing_clearance(env, command_name="twist", target_height=0.05, **_P).item() == 0.0
    _step(env, z4, z4, [[True, False, False, False]])
    pay = xr.swing_clearance(env, command_name="twist", target_height=0.05, **_P).item()
    assert abs(pay - 1.0) < 1e-6, pay        # 6 cm peak, saturated at the 5 cm target
    q = xr.clearance_quality(env, h_gate=0.04, **_P)
    assert abs(q[0, 0].item() - 1.0) < 1e-6 and q[0, 1:].abs().sum() == 0
    # A 1.5 cm skim earns 0.3 and a quality of 0.375.
    _step(env, [[0.1, 0, 0, 0]], [[0.015, 0, 0, 0]], no)
    xr.swing_peak_state(env, **_P)            # every step is observed in training
    _step(env, z4, z4, [[True, False, False, False]])
    pay = xr.swing_clearance(env, command_name="twist", target_height=0.05, **_P).item()
    assert abs(pay - 0.3) < 1e-6, pay
    assert abs(xr.clearance_quality(env, h_gate=0.04, **_P)[0, 0].item() - 0.375) < 1e-6


def test_contact_flicker_is_not_a_swing():
    env = _env(1)
    _step(env, [[0.1, 0, 0, 0]], [[0.05, 0, 0, 0]], [[False] * 4])
    xr.swing_peak_state(env, **_P)
    _step(env, [[0.0] * 4], [[0.0] * 4], [[True, False, False, False]])
    assert abs(xr.clearance_quality(env, h_gate=0.04, **_P)[0, 0].item() - 1.0) < 1e-6
    # one step off the ground in stance (20 ms, no lift): no pay, quality kept
    _step(env, [[0.02, 0, 0, 0]], [[0.0] * 4], [[False] * 4])
    xr.swing_peak_state(env, **_P)
    _step(env, [[0.0] * 4], [[0.0] * 4], [[True, False, False, False]], last_air=0.02)
    assert xr.swing_clearance(env, command_name="twist", **_P).item() == 0.0
    assert abs(xr.clearance_quality(env, h_gate=0.04, **_P)[0, 0].item() - 1.0) < 1e-6


def test_state_is_cached_per_step_and_reset_on_new_episodes():
    env = _env(2)
    _step(env, [[0.1, 0, 0, 0]] * 2, [[0.05, 0, 0, 0]] * 2, [[False] * 4] * 2)
    a = xr.swing_peak_state(env, **_P)
    b = xr.swing_peak_state(env, **_P)
    assert a is b                              # second caller in the same step reuses it
    _step(env, [[0.0] * 4] * 2, [[0.0] * 4] * 2, [[True, False, False, False]] * 2)
    s = xr.swing_peak_state(env, **_P)
    assert torch.allclose(s["last"][:, 0], torch.tensor([0.05, 0.05]))
    env.episode_length_buf = torch.tensor([1, 10])   # env 0 just reset
    _step(env, [[0.0] * 4] * 2, [[0.0] * 4] * 2, [[False] * 4] * 2)
    s = xr.swing_peak_state(env, **_P)
    assert s["last"][0, 0] == 0.0 and abs(s["last"][1, 0].item() - 0.05) < 1e-6


def test_mirror_actor_is_exactly_equivariant():
    obs = TensorDict({"actor": torch.zeros(1, 360), "estimator_target": torch.zeros(1, 3)}, batch_size=[1])
    m = VelocityEstimatorMLPModel(
        obs, {"actor": ["actor"]}, "actor", 16, hidden_dims=(64, 32), activation="elu",
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"},
        estimator_hidden_dims=(32, 16), mirror=True,
    )
    oi, os_, ai, as_ = mirror_maps(360)
    x = torch.randn(16, 360)
    with torch.no_grad():
        a = m(TensorDict({"actor": x}, batch_size=[16]))
        am = m(TensorDict({"actor": x[:, oi] * os_}, batch_size=[16]))
    assert (am - a[:, ai] * as_).abs().max() < 1e-5
