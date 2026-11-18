"""SprintTrotStrideLegClearGait: task diff vs LegClearRobust and the sprint
gait kernels (CPU).

    pytest tests/test_leg_clear_gait.py -q
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

ROBUST = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearRobustH12BlendXml-Dhav1w-Phase1"
GAIT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearGaitH12BlendXml-Dhav1w-Phase1"
NEW = {"sprint_stance_knee", "sprint_swing_fold", "stride_frequency_sprint"}


def test_gait_task_changes_only_what_it_says():
    env, ref = load_env_cfg(GAIT), load_env_cfg(ROBUST)
    for k in ("observations", "actions", "terminations", "curriculum"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert [s.name for s in env.scene.sensors] == [s.name for s in ref.scene.sensors]
    assert _norm(load_rl_cfg(GAIT)) == _norm(load_rl_cfg(ROBUST))
    assert load_runner_cls(GAIT) is load_runner_cls(ROBUST)

    # commands: headroom off, lat-acc at track_yaw_at_speed's
    tw, tr = env.commands["twist"], ref.commands["twist"]
    assert (tw.headroom_payload_mps, tw.headroom_row_mps) == (0.0, 0.0)
    assert tw.max_lat_acc == env.rewards["track_yaw_at_speed"].params["max_lat_acc"] == 3.0
    tw2 = copy.deepcopy(tw)
    for f in ("headroom_payload_mps", "headroom_row_mps", "max_lat_acc"):
        setattr(tw2, f, getattr(tr, f))
    assert _norm(tw2) == _norm(tr)

    # events: flat sprints pushed with the row again, nothing else
    p, pr = dict(env.events["push_force"].params), dict(ref.events["push_force"].params)
    assert p.pop("exempt_sprint_terrains") == () and pr.pop("exempt_sprint_terrains") == ("flat",)
    assert p == pr
    for name in set(env.events) - {"push_force"}:
        assert _norm(env.events[name]) == _norm(ref.events[name]), name

    # rewards: three new terms, flight_penalty wrapped, the rest unchanged
    assert set(env.rewards) - set(ref.rewards) == NEW and set(ref.rewards) <= set(env.rewards)
    for name in set(ref.rewards) - {"flight_penalty"}:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name
    fp = env.rewards["flight_penalty"]
    assert fp.func is xr.speed_terrain_relaxed and fp.weight == ref.rewards["flight_penalty"].weight
    assert fp.params["_inner"].endswith(".flight_penalty") and fp.params["_terrains"] == ("flat",)
    assert (fp.params["_v0"], fp.params["_v1"], fp.params["_relax"]) == (4.5, 5.5, 1.0)
    assert fp.params["max_air_wheels"] == 2
    sf = env.rewards["stride_frequency_sprint"]
    assert sf.func is xr.terrain_scaled and set(sf.params["_gains"].values()) == {0.0}
    assert "flat" not in sf.params["_gains"] and len(sf.params["_gains"]) == 5
    assert (sf.params["ref_period"], sf.params["min_period"]) == (0.28, 0.22)
    # the base config is not edited in place
    assert load_env_cfg(ROBUST).rewards["flight_penalty"].func is xr.flight_penalty


def test_gait_play_builds():
    play = load_env_cfg(GAIT, play=True)
    assert NEW <= set(play.rewards)


def _env(cmd_vx, air, calf, flat=True):
    n = len(cmd_vx)
    gen = SimpleNamespace(curriculum=True, sub_terrains={"flat": None, "random_rough": None})
    terrain = SimpleNamespace(terrain_types=torch.full((n,), 0 if flat else 1))
    contact = SimpleNamespace(data=SimpleNamespace(current_air_time=torch.tensor(air, dtype=torch.float)))
    robot = SimpleNamespace(data=SimpleNamespace(joint_pos=torch.tensor(calf, dtype=torch.float)))
    cm = SimpleNamespace(get_command=lambda name: torch.tensor([[v, 0.0, 0.0] for v in cmd_vx]))

    class Scene(dict):
        pass

    scene = Scene(robot=robot, contact=contact)
    scene.terrain = terrain
    return SimpleNamespace(num_envs=n, device="cpu", scene=scene, command_manager=cm,
                           cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))))


CFG = SimpleNamespace(name="robot", joint_ids=slice(None))


def test_sprint_stance_knee():
    kw = dict(sensor_name="contact", command_name="twist", target=-1.1, std=0.15, asset_cfg=CFG)
    # all four down at target: 1; two down at target, two up anywhere: 1; nothing down: 0
    e = _env([6.0, 6.0, 6.0], [[0, 0, 0, 0], [0, 0.1, 0.1, 0], [0.1] * 4],
             [[-1.1] * 4, [-1.1, -2.0, -2.0, -1.1], [-1.1] * 4])
    assert torch.allclose(xr.sprint_stance_knee(e, **kw), torch.tensor([1.0, 1.0, 0.0]))
    # one std off: exp(-1)
    e = _env([6.0], [[0, 0, 0, 0]], [[-1.25] * 4])
    assert torch.allclose(xr.sprint_stance_knee(e, **kw), torch.tensor([torch.exp(torch.tensor(-1.0))]))
    # gated: slow command and off the flat column pay nothing; 5.0 m/s pays half
    assert xr.sprint_stance_knee(_env([4.0], [[0] * 4], [[-1.1] * 4]), **kw).item() == 0.0
    assert xr.sprint_stance_knee(_env([6.0], [[0] * 4], [[-1.1] * 4], flat=False), **kw).item() == 0.0
    assert torch.allclose(xr.sprint_stance_knee(_env([5.0], [[0] * 4], [[-1.1] * 4]), **kw), torch.tensor([0.5]))


def test_sprint_swing_fold():
    kw = dict(sensor_name="contact", command_name="twist", min_calf=-1.5, scale=0.2, asset_cfg=CFG)
    # swing legs folded 0.2 past the limit cost 1 each, stance legs nothing
    e = _env([6.0, 6.0], [[0.1, 0, 0, 0.1], [0.1] * 4], [[-1.7, -2.5, -2.5, -1.7], [-1.4] * 4])
    assert torch.allclose(xr.sprint_swing_fold(e, **kw), torch.tensor([0.5, 0.0]))
    assert xr.sprint_swing_fold(_env([6.0], [[0.1] * 4], [[-1.7] * 4], flat=False), **kw).item() == 0.0


def test_speed_terrain_relaxed():
    inner = "fake.module.flight"
    xr._SPEED_RELAXED_INNER[inner] = lambda env, **kw: torch.ones(env.num_envs)
    try:
        kw = dict(_inner=inner, _v0=4.5, _v1=5.5, _relax=1.0, _terrains=("flat",))
        out = xr.speed_terrain_relaxed(_env([3.0, 5.0, 6.0], [[0] * 4] * 3, [[0.0] * 4] * 3), **kw)
        assert torch.allclose(out, torch.tensor([1.0, 0.5, 0.0]))
        out = xr.speed_terrain_relaxed(_env([6.0], [[0] * 4], [[0.0] * 4], flat=False), **kw)
        assert out.item() == 1.0
    finally:
        xr._SPEED_RELAXED_INNER.pop(inner, None)
