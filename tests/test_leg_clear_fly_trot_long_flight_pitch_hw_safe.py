"""SprintTrotStrideLegClearFlyTrotLongFlightPitchHwSafe: task diff vs
LongFlight, the HwSafe terms, the TO pitch grid and the pitch kernel (CPU).

    pytest tests/test_leg_clear_fly_trot_long_flight_pitch_hw_safe.py -q
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_long_flight_pitch_hw_safe_h12_env_cfg as pc,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

LONG = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotLongFlightH12BlendXml-Dhav1w-Phase1"
HW_SAFE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearHwSafeH12BlendXml-Dhav1w-Phase1"
PITCH = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotLongFlightPitchHwSafeH12BlendXml-Dhav1w-Phase1"
HW = {"calf_limit_overrun", "calf_over_no_load", "wheel_over_no_load"}


def test_pitch_task_changes_only_what_it_says():
    env, ref, hw = load_env_cfg(PITCH), load_env_cfg(LONG), load_env_cfg(HW_SAFE)
    for k in ("observations", "actions", "terminations", "curriculum", "commands", "events", "scene", "sim"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert (env.decimation, env.episode_length_s) == (ref.decimation, ref.episode_length_s)
    assert set(env.rewards) == set(ref.rewards) | HW | {"sprint_pitch"}
    for name in set(ref.rewards) - HW:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    for name in HW:  # exactly HwSafe's terms
        assert _norm(env.rewards[name]) == _norm(hw.rewards[name]), name
    p = env.rewards["sprint_pitch"]
    assert p.func is xr.sprint_pitch_to and p.weight == pc.PITCH_WEIGHT == -20.0
    assert (p.params["v0"], p.params["v1"], p.params["band"]) == (3.2, 4.2, pc.PITCH_BAND)
    assert set(p.params["terrains"]) == set(env.scene.terrain.terrain_generator.sub_terrains)
    assert "sprint_pitch" not in load_env_cfg(LONG).rewards  # parent untouched
    assert load_env_cfg(PITCH, play=True).rewards["sprint_pitch"].weight == pc.PITCH_WEIGHT


def test_pitch_rl_cfg_and_runner_as_fly_trot():
    assert _norm(load_rl_cfg(PITCH)) == _norm(load_rl_cfg(LONG))
    assert load_runner_cls(PITCH) is load_runner_cls(LONG)


def test_pitch_grid_matches_the_to_results():
    root = Path(__file__).resolve().parents[1] / "analysis" / "feasibility"
    for k, kg in enumerate(pc.KG_GRID):
        for j, v in enumerate(pc.V_GRID):
            d = json.loads((root / f"trot_v{v:g}_p{kg:g}_t1.json").read_text())
            assert d["ok"]
            assert pc.PITCH_GRID_DEG[k][j] == pytest.approx(sum(d["pitch_deg"]) / 2, abs=0.051)
            assert pc.PITCH_GRID[k][j] == pytest.approx(math.radians(pc.PITCH_GRID_DEG[k][j]), abs=1e-5)


def _pitch_cost(monkeypatch, pitch_deg, target_deg):
    p = torch.tensor([math.radians(a) for a in pitch_deg])
    g = torch.stack([torch.sin(p), torch.zeros_like(p), -torch.cos(p)], dim=1)  # nose-down pitch p
    monkeypatch.setattr(xr, "to_gait_target", lambda *a, **k: torch.full_like(p, math.radians(target_deg)))
    monkeypatch.setattr(xr, "sprint_gate", lambda *a, **k: torch.ones_like(p))
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=g))})
    return xr.sprint_pitch_to(env, command_name="twist", v_grid=(), kg_grid=(), pitch_grid=(), band=pc.PITCH_BAND).tolist()


def test_pitch_cost(monkeypatch):
    band = math.degrees(pc.PITCH_BAND)
    got = _pitch_cost(monkeypatch, [-4.0, -1.5, -7.0, 10.0, -20.0], target_deg=-4.0)
    want = [0.0, 0.0, 0.0, math.radians(14.0 - band) ** 2, math.radians(16.0 - band) ** 2]
    assert got == pytest.approx(want, abs=1e-6)
    # 36899's +10 deg against P* -4 deg at 5.5 m/s costs ~0.7 /s at PITCH_WEIGHT
    assert -pc.PITCH_WEIGHT * got[3] == pytest.approx(0.74, abs=0.03)
