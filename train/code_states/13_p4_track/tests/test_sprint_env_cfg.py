"""Phase3-Sprint task: the stage-5 env on the evaluator's contact with the speed-stack rewards
re-weighted for leg propulsion past the rolling limit (analysis/reward_audit_stage5.md)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import EVAL_COLLISION
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import dhav1w_phase3_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_sprint2_env_cfg import dhav1w_phase3_sprint2_env_cfg
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_sprint_env_cfg import dhav1w_phase3_sprint_env_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cfg():
    return dhav1w_phase3_sprint_env_cfg(stage=5)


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
    base = dhav1w_phase3_env_cfg(stage=5)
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


def test_sprint2_exam_hysteresis_and_quieter_policy():
    """Round 2: demote only above 0.70 m/s at-cap error (promote < 0.50 -> a hysteresis band; the
    Sprint run cycled 3.2 <-> 4.0 with both at 0.50), std cap 0.4 and entropy 0.001 (stage 8's
    values: the Sprint run ended with all hips and wheels pinned at the 0.5 cap)."""
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase3_sprint2_rl_cfg, rl_cfg

    c2 = dhav1w_phase3_sprint2_env_cfg(stage=5)
    p = c2.curriculum["speed_levels"].params
    assert p["max_abs_err_up"] == 0.50 and p["max_abs_err_down"] == 0.70
    assert "wheel_brake" in c2.rewards and c2.rewards["sprint_speed"].weight == 2.0
    r = phase3_sprint2_rl_cfg.dhav1w_phase3_sprint2_ppo_runner_cfg(stage=5)
    assert r.algorithm.entropy_coef == 0.001
    assert r.actor.distribution_cfg["std_range"][1] == 0.4
    assert r.actor.mirror is True
    base = rl_cfg.dhav1w_phase3_ppo_runner_cfg(stage=5)
    assert base.algorithm.entropy_coef == 0.003 and base.actor.distribution_cfg["std_range"][1] == 0.5


def test_sprint_family_is_stage5_without_xt_stage():
    """A3: phase3_stage() defaults to 8 when XT_STAGE is unset, which would silently build the
    stage-8 env (lateral_trot_sync) and actor (wheel_ff) for a stage-5 fine-tune. The
    EvalContact/Sprint/Sprint2 tasks are pinned to stage 5."""
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import load_env_cfg, load_rl_cfg\n"
        "for t in ('EvalContact', 'Sprint', 'Sprint2'):\n"
        "    tid = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-' + t\n"
        "    assert 'lateral_trot_sync' not in load_env_cfg(tid).rewards, t\n"
        "    assert getattr(load_rl_cfg(tid).actor, 'wheel_ff', None) is None, t\n"
        "print('STAGE5')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "STAGE5" in out.stdout
