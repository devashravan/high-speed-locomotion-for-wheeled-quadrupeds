"""SprintTrotStrideLegClearFlyTrotRsi: task diff vs JointRef, the generated
speed-capped reference, and the RSI command's reference lookup (CPU).

    pytest tests/test_leg_clear_fly_trot_rsi.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity import mdp
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_rsi_h12_env_cfg as rsi
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import to_rsi_reference as ref

PARENT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotJointRefH12BlendXml-Dhav1w-Phase1"
TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiH12BlendXml-Dhav1w-Phase1"
SRC = Path(__file__).resolve().parents[1] / "runs" / "to_speedcap"


def test_rsi_task_keeps_the_deploy_contract_and_network():
    env, par = load_env_cfg(TASK), load_env_cfg(PARENT)
    for k in ("observations", "actions", "terminations", "events", "scene", "sim"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    assert (env.decimation, env.episode_length_s) == (par.decimation, par.episode_length_s)
    assert _norm(load_rl_cfg(TASK)) == _norm(load_rl_cfg(PARENT))
    assert load_runner_cls(TASK) is load_runner_cls(PARENT)
    # commands: the parent's, plus rsi last; twist differs only in the sprint lane's top
    assert list(env.commands) == list(par.commands) + ["rsi"]
    for name in par.commands:
        if name != "twist":
            assert _norm(env.commands[name]) == _norm(par.commands[name]), name
    tw, ptw = env.commands["twist"], par.commands["twist"]
    assert tw.sprint_range == (ptw.sprint_range[0], rsi.V_TOP)
    assert _norm(tw.ranges) == _norm(ptw.ranges)  # deploy.yaml limits unchanged
    c = env.commands["rsi"]
    assert isinstance(c, mdp.ReferenceStateInitCommandCfg) and not hasattr(c, "ranges")
    assert (c.prob, c.v_range, c.terrain_names, c.reference_module) == (rsi.RSI_PROB, rsi.RSI_V, ("flat",), ref.__name__)
    assert load_env_cfg(TASK, play=True).commands["rsi"].prob == 0.0
    assert env.curriculum["speed_levels"].params["x_max"] == rsi.V_TOP


def test_rsi_task_rewards():
    env, par = load_env_cfg(TASK), load_env_cfg(PARENT)
    assert set(env.rewards) == set(par.rewards) - set(rsi.PRUNED)
    changed = {"sprint_joint_ref", "sprint_stride_period_to", "sprint_speed", "directional_progress"}
    p = env.rewards["sprint_stride_period_to"].params
    assert (p["v_grid"], p["kg_grid"], p["period_grid"]) == (ref.V_GRID, ref.KG_GRID, ref.PERIOD)
    for name in set(env.rewards) - changed:
        assert _norm(env.rewards[name]) == _norm(par.rewards[name]), name
    p = env.rewards["sprint_joint_ref"].params
    assert (p["v_grid"], p["kg_grid"], p["joint_ref"], p["period_grid"]) == (ref.V_GRID, ref.KG_GRID, ref.JOINT_REF, ref.PERIOD)
    assert env.rewards["sprint_speed"].params["v_ceiling"] == rsi.V_TOP
    assert env.rewards["directional_progress"].params["max_progress_rate"] == rsi.V_TOP
    for name in rsi.PRUNED:
        assert name in par.rewards and name not in env.rewards, name


@pytest.mark.skipif(not SRC.exists(), reason="speed-capped TO results not present")
def test_reference_is_the_speed_capped_trajectory():
    base, legs = np.asarray(ref.BASE), np.asarray(ref.LEGS)
    P = ref.N_PHASE
    for k, kg in enumerate(ref.KG_GRID):
        for i, v in enumerate(ref.V_GRID):
            d = json.loads((SRC / f"trot_v{v:g}_p{kg:g}_t1_cap.json").read_text())
            q, qd = np.asarray(d["traj"]["q"]), np.asarray(d["traj"]["qd"])
            assert ref.PERIOD[k][i] == pytest.approx(d["period"], abs=1e-4)
            assert base[k, i, :, 0] == pytest.approx([q[1, 0], q[2, 0], qd[0, 0], qd[1, 0], qd[2, 0]], abs=1e-3)
            # phase 0: FL / RR are TO legs FA / RA at t = 0; FR / RL are FB / RB
            for leg, row in ((0, 3), (1, 9), (2, 12), (3, 6)):
                assert legs[k, i, leg, 0:2, 0] == pytest.approx(q[row:row + 2, 0], abs=1e-3)
                assert legs[k, i, leg, 4, 0] == pytest.approx(qd[row + 2, 0], abs=1e-2)
            # half a cycle later the diagonals have swapped (FR now where FL was at 0)
            assert legs[k, i, 1, 0:2, P // 2] == pytest.approx(q[3:5, 0], abs=1e-3)
            assert np.allclose(np.asarray(ref.JOINT_REF[k][i]), legs[k, i][[0, 0, 3, 3], [0, 1, 0, 1]], atol=1e-6)
    # hardware: calves inside their range, joint speeds at most the no-load speed
    assert np.all((legs[..., 1, :] >= -2.80) & (legs[..., 1, :] <= -0.86 + 1e-4))
    assert np.abs(legs[..., 3, :]).max() <= 9.516 * 1.001 and np.abs(legs[..., 4, :]).max() <= 45.0 * 1.001


def _lookup_term() -> mdp.ReferenceStateInitCommand:
    t = object.__new__(mdp.ReferenceStateInitCommand)
    t._v = torch.tensor(ref.V_GRID)
    t._kg = torch.tensor(ref.KG_GRID)
    t._period = torch.tensor(ref.PERIOD)
    t._base = torch.tensor(ref.BASE)
    t._legs = torch.tensor(ref.LEGS)
    return t


def test_lookup_on_grid_between_grid_points_and_wrapping():
    t = _lookup_term()
    base, legs = torch.tensor(ref.BASE), torch.tensor(ref.LEGS)
    P = ref.N_PHASE
    # on a grid point and a phase sample: the table itself
    per, b, lg = t.lookup(torch.tensor([6.0]), torch.tensor([15.0]), torch.tensor([5 / P]))
    assert per.item() == pytest.approx(ref.PERIOD[1][2], abs=1e-6)
    assert torch.allclose(b[0], base[1, 2, :, 5], atol=1e-5) and torch.allclose(lg[0], legs[1, 2, :, :, 5], atol=1e-5)
    # halfway in speed, payload and phase: the mean of the eight corners
    per, b, lg = t.lookup(torch.tensor([6.25]), torch.tensor([7.5]), torch.tensor([5.5 / P]))
    corners = base[:, 2:4, :, 5:7]
    assert torch.allclose(b[0], corners.mean(dim=(0, 1, 3)), atol=1e-5)
    assert per.item() == pytest.approx(float(torch.tensor(ref.PERIOD)[:, 2:4].mean()), abs=1e-6)
    # the phase wraps: just below 1 blends the last sample with the first
    _, b, _ = t.lookup(torch.tensor([5.0]), torch.tensor([0.0]), torch.tensor([(P - 0.5) / P]))
    assert torch.allclose(b[0], 0.5 * (base[0, 0, :, -1] + base[0, 0, :, 0]), atol=1e-5)
    # outside the grid: clamped
    _, b, _ = t.lookup(torch.tensor([9.0]), torch.tensor([20.0]), torch.tensor([0.0]))
    assert torch.allclose(b[0], base[1, -1, :, 0], atol=1e-5)
