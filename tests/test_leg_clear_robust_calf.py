"""SprintTrotStrideLegClearRobustCalf: task diff vs LegClearRobust, the calf
speed soft limit and the two-stage lin_vel_z relax (CPU).

    pytest tests/test_leg_clear_robust_calf.py -q
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import KNEE_NO_LOAD_SPEED
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

ROBUST = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearRobustH12BlendXml-Dhav1w-Phase1"
CALF = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearRobustCalfH12BlendXml-Dhav1w-Phase1"


def test_calf_task_changes_only_two_rewards():
    for play in (False, True):
        env, ref = load_env_cfg(CALF, play=play), load_env_cfg(ROBUST, play=play)
        for k in ("observations", "actions", "terminations", "commands", "events", "curriculum"):
            assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), (k, play)
        assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
        assert set(env.rewards) - set(ref.rewards) == {"calf_speed_soft_limit"}
        assert set(ref.rewards) <= set(env.rewards)
        for name in set(ref.rewards) - {"lin_vel_z"}:
            assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
        c = env.rewards["calf_speed_soft_limit"]
        assert c.weight == -2.0 and c.params["no_load_speed"] == KNEE_NO_LOAD_SPEED
        assert (c.params["soft_limit"], c.params["v0"], c.params["v1"]) == (0.85, 4.2, 5.0)
        assert c.params["asset_cfg"].joint_names == (".*_calf_joint",)
        z, zr = env.rewards["lin_vel_z"], ref.rewards["lin_vel_z"]
        assert z.func is xr.speed_relaxed_two_stage and zr.func is xr.speed_relaxed
        assert z.weight == zr.weight
        p = dict(z.params)
        assert (p.pop("_v2"), p.pop("_v3"), p.pop("_relax2")) == (5.0, 5.5, 0.3)
        assert _norm(p) == _norm(zr.params)
    assert _norm(load_rl_cfg(CALF)) == _norm(load_rl_cfg(ROBUST))
    assert load_runner_cls(CALF) is load_runner_cls(ROBUST)
    # the base config is not edited in place
    assert load_env_cfg(ROBUST).rewards["lin_vel_z"].func is xr.speed_relaxed


def _env(cmd_vx, joint_vel):
    data = SimpleNamespace(joint_vel=torch.tensor(joint_vel, dtype=torch.float))
    cm = SimpleNamespace(get_command=lambda name: torch.tensor([[v, 0.0, 0.0] for v in cmd_vx]))
    return SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, command_manager=cm)


def test_calf_speed_soft_limit_kernel():
    nl = KNEE_NO_LOAD_SPEED
    cfg = SimpleNamespace(name="robot", joint_ids=slice(None))
    kw = dict(no_load_speed=nl, soft_limit=0.85, command_name="twist", v0=4.2, v1=5.0, asset_cfg=cfg)
    # under the soft limit: free; at no-load speed: 1 per joint
    under = [0.8 * nl, -0.8 * nl, 0.5 * nl, 0.0]
    full = [nl, -nl, nl, -nl]
    out = xr.calf_speed_soft_limit(_env([6.0, 6.0], [under, full]), **kw)
    assert torch.allclose(out, torch.tensor([0.0, 1.0]))
    # one joint halfway between soft and no-load: (0.5)^2 / 4 joints
    half = [0.925 * nl, 0.0, 0.0, 0.0]
    assert torch.allclose(xr.calf_speed_soft_limit(_env([6.0], [half]), **kw), torch.tensor([0.0625]))
    # gated on the command: nothing at 4 m/s, half at 4.6 m/s
    out = xr.calf_speed_soft_limit(_env([4.0, 4.6], [full, full]), **kw)
    assert torch.allclose(out, torch.tensor([0.0, 0.5]), atol=1e-6)


def test_speed_relaxed_two_stage():
    inner = "xterra_loco.mjlab.tasks.velocity.mdp.go2_parity_rewards.lin_vel_z_l2"
    calls = []

    def fake(env, **kw):
        calls.append(kw)
        return torch.ones(env.command_manager.get_command("twist").shape[0])

    xr._SPEED_RELAXED_INNER[inner] = fake
    try:
        env = _env([2.0, 4.2, 5.25, 6.0], [[0.0]] * 4)
        kw = dict(_inner=inner, _cmd="twist", _v0=3.2, _v1=4.2, _relax=0.5, foo=1)
        two = xr.speed_relaxed_two_stage(env, _v2=5.0, _v3=5.5, _relax2=0.3, **kw)
        assert torch.allclose(two, torch.tensor([1.0, 0.5, 0.35, 0.2]))
        # with _relax2 = 0 it is speed_relaxed
        assert torch.allclose(xr.speed_relaxed_two_stage(env, **kw), xr.speed_relaxed(env, **kw))
        assert all(c == {"foo": 1} for c in calls)
    finally:
        xr._SPEED_RELAXED_INNER.pop(inner, None)
