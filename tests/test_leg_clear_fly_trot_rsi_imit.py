"""SprintTrotStrideLegClearFlyTrotRsiImit: task diff vs Rsi and the trunk
reference kernel (CPU, no simulator).

    pytest tests/test_leg_clear_fly_trot_rsi_imit.py -q
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity import mdp
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_rsi_imit_h12_env_cfg as imit
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import to_rsi_reference as ref
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

PARENT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiH12BlendXml-Dhav1w-Phase1"
TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12BlendXml-Dhav1w-Phase1"


def test_imit_task_changes_only_the_imitation_rewards():
    env, par = load_env_cfg(TASK), load_env_cfg(PARENT)
    for k in ("observations", "actions", "terminations", "events", "scene", "sim", "commands", "curriculum"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    assert (env.decimation, env.episode_length_s) == (par.decimation, par.episode_length_s)
    assert _norm(load_rl_cfg(TASK)) == _norm(load_rl_cfg(PARENT))
    assert load_runner_cls(TASK) is load_runner_cls(PARENT)
    assert set(env.rewards) == set(par.rewards) | {"sprint_trunk_ref", "sprint_hip_ref"}
    for name in set(par.rewards) - {"sprint_joint_ref"}:
        assert _norm(env.rewards[name]) == _norm(par.rewards[name]), name
    jr, pjr = env.rewards["sprint_joint_ref"], par.rewards["sprint_joint_ref"]
    assert (jr.weight, pjr.weight) == (imit.JOINT_REF_WEIGHT, 4.0)
    assert _norm(jr.params) == _norm(pjr.params)
    t = env.rewards["sprint_trunk_ref"]
    assert t.func is mdp.sprint_trunk_ref_to and t.weight == imit.TRUNK_REF_WEIGHT
    assert t.params["base_ref"] == ref.BASE and t.params["period_grid"] == ref.PERIOD
    assert t.params["terrains"] == ("flat",)
    assert (t.params["v0"], t.params["v1"]) == (jr.params["v0"], jr.params["v1"])
    h = env.rewards["sprint_hip_ref"]
    assert h.func is mdp.sprint_joint_level and h.weight == imit.HIP_REF_WEIGHT
    assert (h.params["target"], h.params["std"]) == (0.0, imit.HIP_REF_STD)
    assert tuple(h.params["asset_cfg"].joint_names) == ("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint")
    assert (h.params["v0"], h.params["v1"], h.params["terrains"]) == (jr.params["v0"], jr.params["v1"], jr.params["terrains"])


def _fake_env(pitch: float, height: float, td_age: list[float], vx: float = 6.0):
    """A stand-in env for :func:`sprint_trunk_ref_to` with the stride state,
    gate and table lookups bypassed (monkeypatched below)."""
    g = torch.tensor([[math.sin(pitch), 0.0, -math.cos(pitch)]])
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=g, root_link_pos_w=torch.tensor([[0.0, 0.0, height]])))
    scene = type("Scene", (), {"__getitem__": lambda self, k: {"robot": robot}[k], "env_origins": torch.zeros(1, 3)})()
    return SimpleNamespace(
        scene=scene, episode_length_buf=torch.tensor([100]), step_dt=0.02, device="cpu",
        _xt_stride={"td_t": torch.tensor([[2.0 - a for a in td_age]])},  # now = 100 x 0.02 = 2 s
    )


@pytest.fixture
def patched(monkeypatch):
    k, i = 0, 2  # 0 kg, 6.0 m/s
    monkeypatch.setattr(xr, "_stride_state", lambda *a, **kw: None)
    monkeypatch.setattr(xr, "sprint_gate", lambda *a, **kw: torch.ones(1))
    monkeypatch.setattr(xr, "to_gait_target", lambda *a, **kw: torch.tensor([ref.PERIOD[k][i]]))
    monkeypatch.setattr(xr, "_to_table", lambda *a, **kw: torch.tensor([ref.BASE[k][i]]))
    return torch.tensor(ref.BASE[k][i]), ref.PERIOD[k][i]


def _call(env):
    return xr.sprint_trunk_ref_to(env, "s", None, "twist", ref.V_GRID, ref.KG_GRID, ref.BASE, ref.PERIOD,
                                  std_pitch=imit.TRUNK_REF_STD_PITCH, std_height=imit.TRUNK_REF_STD_HEIGHT)


def test_trunk_kernel_is_one_on_the_reference_and_falls_off(patched):
    base, T = patched
    P = base.shape[-1]
    j = 10  # a phase sample in the first half cycle
    age = j / P * T
    on = _fake_env(float(base[1, j]), float(base[0, j]), [age, age + 0.5 * T, age + 0.5 * T, age])
    assert _call(on).item() == pytest.approx(1.0, abs=1e-4)
    # the latest touchdown of ANY leg sets the phase: a later FR touchdown at the same age gives the same sample
    swap = _fake_env(float(base[1, j]), float(base[0, j]), [age + 0.5 * T, age, age, age + 0.5 * T])
    assert _call(swap).item() == pytest.approx(1.0, abs=1e-4)
    # one std off in pitch (nose down) -> exp(-1); one std off in height -> exp(-1)
    off = _fake_env(float(base[1, j]) + imit.TRUNK_REF_STD_PITCH, float(base[0, j]), [age, 9, 9, 9])
    assert _call(off).item() == pytest.approx(math.exp(-1.0), rel=1e-3)
    off = _fake_env(float(base[1, j]), float(base[0, j]) - imit.TRUNK_REF_STD_HEIGHT, [age, 9, 9, 9])
    assert _call(off).item() == pytest.approx(math.exp(-1.0), rel=1e-3)


def test_trunk_kernel_holds_the_half_cycle_and_needs_a_touchdown(patched):
    base, T = patched
    P = base.shape[-1]
    late = _fake_env(float(base[1, P // 2]), float(base[0, P // 2]), [0.9 * T, 5.0, 5.0, 5.0])
    assert _call(late).item() == pytest.approx(1.0, abs=1e-4)  # past half a cycle: held at P / 2
    nan = float("nan")
    none = _fake_env(float(base[1, 0]), float(base[0, 0]), [0.0] * 4)
    none._xt_stride = {"td_t": torch.full((1, 4), nan)}
    assert _call(none).item() == 0.0


def test_hip_level_kernel(monkeypatch):
    monkeypatch.setattr(xr, "sprint_gate", lambda *a, **kw: torch.ones(2))
    q = torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, -0.19, 0.20]])  # straight; 39300's dash (rear ~11 deg in)
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=q))
    env = SimpleNamespace(scene={"robot": robot})
    cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    k = xr.sprint_joint_level(env, "twist", 0.0, imit.HIP_REF_STD, cfg)
    assert k[0].item() == pytest.approx(1.0)
    expect = (2 + math.exp(-(0.19 / 0.1) ** 2) + math.exp(-(0.20 / 0.1) ** 2)) / 4
    assert k[1].item() == pytest.approx(expect, rel=1e-5) and k[1].item() < 0.52
