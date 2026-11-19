"""SprintTrotStrideLegClearFlyTrotJointRef: task diff vs LongFlightPitchHwSafe,
the generated TO joint reference, the grid interpolation and the reward
kernel (CPU).

    pytest tests/test_leg_clear_fly_trot_joint_ref.py -q
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_joint_ref_h12_env_cfg as jr
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import to_joint_reference as ref
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

PARENT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotLongFlightPitchHwSafeH12BlendXml-Dhav1w-Phase1"
TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotJointRefH12BlendXml-Dhav1w-Phase1"
FEAS = Path(__file__).resolve().parents[1] / "analysis" / "feasibility"


def test_joint_ref_task_adds_only_the_reference_term():
    env, par = load_env_cfg(TASK), load_env_cfg(PARENT)
    for k in ("observations", "actions", "terminations", "curriculum", "commands", "events", "scene", "sim"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    assert (env.decimation, env.episode_length_s) == (par.decimation, par.episode_length_s)
    assert set(env.rewards) == set(par.rewards) | {"sprint_joint_ref"}
    for name in par.rewards:
        assert _norm(env.rewards[name]) == _norm(par.rewards[name]), name
    t = env.rewards["sprint_joint_ref"]
    assert t.func is xr.sprint_joint_ref_to and t.weight == jr.JOINT_REF_WEIGHT
    p = t.params
    assert (p["v0"], p["v1"], p["std"], p["terrains"]) == (4.5, 5.5, jr.JOINT_REF_STD, jr.FLY_TERRAINS)
    assert p["joint_ref"] == ref.JOINT_REF and (p["v_grid"], p["kg_grid"]) == (ref.V_GRID, ref.KG_GRID)
    assert p["asset_cfg"].joint_names == tuple(f"{leg}_{j}_joint" for leg in ("FL", "FR", "RL", "RR") for j in ("thigh", "calf"))
    assert p["asset_cfg"].preserve_order
    assert "sprint_joint_ref" not in load_env_cfg(PARENT).rewards
    assert load_env_cfg(TASK, play=True).rewards["sprint_joint_ref"].weight == jr.JOINT_REF_WEIGHT


def test_joint_ref_rl_cfg_and_runner_as_parent():
    assert _norm(load_rl_cfg(TASK)) == _norm(load_rl_cfg(PARENT))
    assert load_runner_cls(TASK) is load_runner_cls(PARENT)


@pytest.mark.skipif(not FEAS.exists(), reason="TO results not present")
def test_reference_is_the_to_trajectory():
    """Phase 0 is diagonal A at touchdown; the swing half is diagonal B's half."""
    t = np.asarray(ref.JOINT_REF)
    assert t.shape == (2, 5, 4, ref.N_PHASE)
    for k, kg in enumerate(ref.KG_GRID):
        for i, v in enumerate(ref.V_GRID):
            d = json.loads((FEAS / f"trot_v{v:g}_p{kg:g}_t1.json").read_text())
            q = np.asarray(d["traj"]["q"])
            assert t[k, i, 0, 0] == pytest.approx(q[3, 0], abs=1e-3) and t[k, i, 1, 0] == pytest.approx(q[4, 0], abs=1e-3)  # FL
            assert t[k, i, 2, 0] == pytest.approx(q[6, 0], abs=1e-3) and t[k, i, 3, 0] == pytest.approx(q[7, 0], abs=1e-3)  # RR
            half = ref.N_PHASE // 2
            assert t[k, i, 0, half] == pytest.approx(q[9, 0], abs=1e-3)  # FR at the start of its half
            assert ref.DUTY[k][i] == pytest.approx(d["duty"], abs=1e-3)
    assert np.all((-2.8 < t[:, :, 1::2]) & (t[:, :, 1::2] < -0.86))  # calves inside the joint range
    assert np.all((-1.7169 < t[:, :, 0::2]) & (t[:, :, 0::2] < 2.5758))  # thighs too


def _cmd_env(vx, kg):
    cmd = torch.tensor([[v, 0.0, 0.0] for v in vx])
    return SimpleNamespace(device="cpu", command_manager=SimpleNamespace(get_command=lambda n: cmd), _kg=torch.tensor(kg))


def test_table_interpolation_matches_to_gait_target(monkeypatch):
    from xterra_loco.mjlab.tasks.velocity.mdp import domain_randomization as dr

    monkeypatch.setattr(dr, "payload_kg", lambda env, ev: env._kg)
    env = _cmd_env([4.0, 5.25, 6.2, 7.5, 5.5], [0.0, 7.5, 15.0, 20.0, 3.0])
    grid = ((0.677, 0.580, 0.523, 0.483, 0.446), (0.531, 0.466, 0.425, 0.386, 0.342))
    a = xr._to_table(env, "twist", ref.V_GRID, ref.KG_GRID, grid)
    b = xr.to_gait_target(env, "twist", ref.V_GRID, ref.KG_GRID, grid)
    assert torch.allclose(a, b, atol=1e-6)
    t = xr._to_table(env, "twist", ref.V_GRID, ref.KG_GRID, ref.JOINT_REF)
    assert t.shape == (5, 4, ref.N_PHASE)
    assert torch.allclose(t[0], torch.tensor(ref.JOINT_REF[0][0]), atol=1e-6)  # 4 m/s, 0 kg -> the 5.0, 0 kg corner


def _reward(monkeypatch, q, td_t, now=1.0, period=0.5, P=10):
    """Reference: thigh = phase, calf = -1 - phase (per leg type), so the expected
    angles at any phase are known; gate 1."""
    B = q.shape[0]
    phase = torch.arange(P) / P
    table = torch.stack([phase, -1 - phase, 2 * phase, -1 - 2 * phase])  # [4, P]
    monkeypatch.setattr(xr, "_stride_state", lambda *a, **k: None)
    monkeypatch.setattr(xr, "to_gait_target", lambda *a, **k: torch.full((B,), period))
    monkeypatch.setattr(xr, "_to_table", lambda *a, **k: table.expand(B, 4, P))
    monkeypatch.setattr(xr, "sprint_gate", lambda *a, **k: torch.ones(B))
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=SimpleNamespace(joint_pos=q.reshape(B, 8)))},
        _xt_stride={"td_t": td_t}, episode_length_buf=torch.full((B,), now / 0.02), step_dt=0.02)
    cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    return xr.sprint_joint_ref_to(env, "s", None, cfg, "twist", (), (), (), (), std=0.3)


def _on_ref(phase):
    """[4 legs, 2] joint angles exactly on the reference at a phase per leg."""
    return torch.tensor([[p, -1 - p] if i < 2 else [2 * p, -1 - 2 * p] for i, p in enumerate(phase)])


def test_on_reference_pays_one_and_off_reference_less(monkeypatch):
    td = torch.tensor([[0.9, 0.95, 0.8, 0.75]])  # phases 0.2, 0.1, 0.4, 0.5 at now 1.0, period 0.5
    phases = [0.2, 0.1, 0.4, 0.5]
    on = _reward(monkeypatch, _on_ref(phases)[None], td)
    assert on.tolist() == pytest.approx([1.0], abs=1e-5)
    off = _on_ref(phases)[None].clone()
    off[0, 0, 0] += 0.3  # FL thigh 0.3 rad off: that leg pays exp(-1)
    assert _reward(monkeypatch, off, td).tolist() == pytest.approx([(3 + math.exp(-1)) / 4], abs=1e-5)


def test_no_touchdown_yet_pays_nothing_and_late_legs_hold_the_end(monkeypatch):
    nan = float("nan")
    td = torch.tensor([[nan, nan, 0.9, nan]])  # only RL has touched down (phase 0.2)
    q = _on_ref([0.0, 0.0, 0.2, 0.0])[None]
    assert _reward(monkeypatch, q, td).tolist() == pytest.approx([0.25], abs=1e-5)
    # a stride far longer than the period holds the last sample (phase 0.9)
    td = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    assert _reward(monkeypatch, _on_ref([0.9] * 4)[None], td).tolist() == pytest.approx([1.0], abs=1e-5)
