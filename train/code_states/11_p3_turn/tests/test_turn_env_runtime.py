"""Phase3-Turn on a real (small) env: turning sprint envs exist, the target the rewards read keeps
||v_xy|| * |wz| within the budget on every step (heading and terrain caps included), the yaw
command is passed through untouched, and stepping with the side pushes stays finite."""
from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest
import torch

N = 96
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def turn_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_turn_env_cfg,
    )

    cfg = dhav1w_phase3_turn_env_cfg(stage=5)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    tw = cfg.commands["twist"]
    tw.rel_sprint_envs = 1.0          # every eligible env sprints ...
    tw.sprint_turn_frac = 0.5         # ... and half of them turn
    tw.rel_standing_envs = 0.0
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def _check_budget(env):
    cmd = env.command_manager.get_command("twist")
    tgt = env.command_manager.get_command("twist_target")
    a = torch.linalg.norm(tgt[:, :2], dim=1) * tgt[:, 2].abs()
    assert torch.all(a <= 1.0 + 1e-4), a.max()
    assert torch.equal(tgt[:, 2], cmd[:, 2])
    return cmd, tgt


def test_turning_sprint_envs_get_a_budgeted_target(turn_env):
    env = turn_env
    tw = env.command_manager.get_term("twist")
    cmd, tgt = _check_budget(env)
    sprint = tw.is_sprint_env
    assert (sprint & (cmd[:, 2] != 0)).any() and (sprint & (cmd[:, 2] == 0)).any()
    sharp = sprint & (cmd[:, 2].abs() * cmd[:, 0] > 1.0)
    assert sharp.any()
    assert torch.all(torch.linalg.norm(tgt[sharp, :2], dim=1) < cmd[sharp, 0])
    straight = sprint & (cmd[:, 2] == 0)
    flat = env.scene.terrain.terrain_types.long() == 0
    assert torch.equal(tgt[straight & flat], cmd[straight & flat])     # the dash lane is untouched


def test_stepping_with_side_pushes_stays_finite_and_within_budget(turn_env):
    env = turn_env
    assert env.cfg.events["push_force"].params["lateral_frac"] == 0.5
    push = env.event_manager.get_term_cfg("push_force").func
    push._interval_time_left[:] = 0.0            # every robot is pushed on the next step
    act_dim = env.action_manager.total_action_dim
    for i in range(25):
        _, rew, *_ = env.step(0.3 * torch.randn(env.num_envs, act_dim, device=env.device))
        if i == 0:
            assert push._active.all()
        assert torch.isfinite(rew).all()
        _check_budget(env)


def test_turn_task_registered_at_stage5():
    code = (
        "import xterra_loco.mjlab.tasks.velocity.config.dhav1w\n"
        "from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg\n"
        "t = 'xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3-Turn'\n"
        "assert t in list_tasks()\n"
        "c = load_env_cfg(t)\n"
        "assert c.commands['twist'].turn_accel_budget == 1.0 and 'twist_target' in c.commands\n"
        "assert c.events['push_force'].params['lateral_frac'] == 0.5\n"
        "r = load_rl_cfg(t)\n"
        "assert r.algorithm.entropy_coef == 0.001 and r.actor.distribution_cfg['std_range'][1] == 0.4\n"
        "print('TURN_OK')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "XT_STAGE"}
    env.update(PYTHONUTF8="1", PYTHONPATH=str(REPO))
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True,
                         text=True, encoding="utf-8", errors="replace", timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "TURN_OK" in out.stdout
