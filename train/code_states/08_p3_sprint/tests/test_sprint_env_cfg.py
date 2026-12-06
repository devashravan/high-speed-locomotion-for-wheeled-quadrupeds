"""Phase3-Sprint task: the stage-5 env on the evaluator's contact with the speed-stack rewards
re-weighted for leg propulsion past the rolling limit (analysis/reward_audit_stage5.md)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase3_env_cfg as p3
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return p3.dhav1w_phase3_sprint_env_cfg(stage=5)


def test_sprint_is_eval_contact(cfg):
    assert cfg.scene.entities["robot"].collisions == (EVAL_COLLISION,)


def test_sprint_gate_moved_to_the_lane_floor(cfg):
    R = cfg.rewards
    for name, t in R.items():
        p = t.params
        for lo, hi in (("_v0", "_v1"), ("speed_v0", "speed_v1"), ("v0", "v1")):
            if lo in p:
                assert (p[lo], p[hi]) == (3.0, 3.5), name


def test_sprint_reward_changes(cfg):
    R = cfg.rewards
    assert R["sprint_speed"].weight == 2.0
    assert R["wheel_air_time"].weight == 1.0 and R["wheel_air_time"].params["min_air"] == 0.05
    assert R["wheel_brake"].func is xr.wheel_brake and R["wheel_brake"].weight == -1e-3
    assert R["ground_reaction_force_moving"].params["reference_force"] == 250.0
    assert R["soft_landing"].func is xr.speed_relaxed
    assert R["soft_landing"].params["max_force"] == 300.0 and R["soft_landing"].params["_relax"] == 0.8
    for name in ("action_rate", "smoothness"):
        assert R[name].func is xr.speed_relaxed and R[name].params["_relax"] == 0.8, name


def test_sprint_speed_exam_gates(cfg):
    p = cfg.curriculum["speed_levels"].params
    assert p["max_fall_frac_up"] == 0.15 and p["max_abs_err_up"] == 0.50


def test_sprint_leaves_stage5_alone():
    base = p3.dhav1w_phase3_env_cfg(stage=5)
    R = base.rewards
    assert "wheel_brake" not in R and R["sprint_speed"].weight == 1.0
    assert R["action_rate"].params["_relax"] == 0.5 and R["action_rate"].params["_v0"] == 3.2
    assert base.curriculum["speed_levels"].params["max_fall_frac_up"] == 0.08


def test_sprint_task_registered():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Sprint'\n"
        "assert t in list_tasks()\n"
        "assert 'wheel_brake' in load_env_cfg(t).rewards\n"
        "print('REGISTERED')\n"
    )
    env = {**os.environ, "XT_STAGE": "5", "PYTHONUTF8": "1", "PYTHONPATH": str(REPO)}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "REGISTERED" in out.stdout
