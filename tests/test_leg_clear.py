"""SprintTrotStrideLegClear: left-right leg clearance reward and the task diff (CPU).

    pytest tests/test_leg_clear.py -q
"""

from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

STRIDE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideH12BlendXml-Dhav1w-Phase1"
CLEAR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1"


def _site_env(y_axles, yaw=0.0):
    B = y_axles.shape[0]
    pos = torch.zeros(B, 4, 3)
    pos[..., 1] = y_axles
    c, s = math.cos(yaw), math.sin(yaw)
    rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    pos_w = pos @ rot.T
    q = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]).expand(B, 4)
    data = SimpleNamespace(site_pos_w=pos_w, root_link_pos_w=torch.zeros(B, 3), root_link_quat_w=q)
    robot = SimpleNamespace(data=data)
    return SimpleNamespace(scene={"robot": robot}), SimpleNamespace(name="robot", site_ids=slice(None))


def test_clearance_is_zero_at_the_default_stance_and_quadratic_below_the_gap():
    y = torch.tensor([[0.1975, -0.1975, 0.1975, -0.1975],   # default: gap 0.395
                      [0.1975, -0.1975, 0.089, -0.089],     # rear 0.178
                      [0.15, -0.15, 0.15, -0.15]])          # both exactly 0.30
    for yaw in (0.0, math.pi / 2):
        env, sites = _site_env(y, yaw)
        out = xr.leg_pair_clearance(env, sites, ((0, 1), (2, 3)), min_gap=0.30, scale=0.05)
        expect = torch.tensor([0.0, ((0.30 - 0.178) / 0.05) ** 2, 0.0])
        assert torch.allclose(out, expect, atol=1e-5), (yaw, out)


def test_leg_clear_task_changes_only_what_it_says():
    env, ref = load_env_cfg(CLEAR), load_env_cfg(STRIDE)
    assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
    assert set(env.rewards) - set(ref.rewards) == {"leg_pair_clearance"}
    assert set(ref.rewards) <= set(env.rewards)
    assert env.rewards["leg_pair_clearance"].weight < 0
    assert env.rewards["leg_pair_clearance"].params["pairs"] == ((0, 1), (2, 3))
    # nothing else
    for k in ("observations", "actions", "events", "terminations", "commands"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    e = copy.copy(env.rewards); r = copy.copy(ref.rewards)
    e.pop("leg_pair_clearance")
    assert _norm(e) == _norm(r)
    assert _norm(env.curriculum) == _norm(ref.curriculum)
    assert _norm(load_rl_cfg(CLEAR)) == _norm(load_rl_cfg(STRIDE))
    assert load_runner_cls(CLEAR) is load_runner_cls(STRIDE)


FLOOR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFloorH12BlendXml-Dhav1w-Phase1"


def test_leg_clear_floor_changes_only_the_cap_floor():
    env, ref = load_env_cfg(FLOOR), load_env_cfg(CLEAR)
    sl, sr = env.curriculum["speed_levels"].params, ref.curriculum["speed_levels"].params
    assert sl["max_drop_below_best"] == 0.4 and sr["max_drop_below_best"] == 0.2
    assert {k: v for k, v in sl.items() if k != "max_drop_below_best"} == {k: v for k, v in sr.items() if k != "max_drop_below_best"}
    for k in ("observations", "actions", "events", "terminations", "commands", "rewards"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    ec = copy.copy(env.curriculum); rc = copy.copy(ref.curriculum)
    ec.pop("speed_levels"); rc.pop("speed_levels")
    assert _norm(ec) == _norm(rc)
    assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
    assert _norm(load_rl_cfg(FLOOR)) == _norm(load_rl_cfg(CLEAR))
    assert load_runner_cls(FLOOR) is load_runner_cls(CLEAR)
