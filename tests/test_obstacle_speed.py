"""Unit tests for ``mdp/obstacle_speed.py`` (stability3): impact-gated lift,
face metrics and the level-gated obstacle speed cap, on small fake envs."""

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import obstacle_speed as osp

DT = 0.02


class _Scene(dict):
    pass


def _env(cmd_x, vx, force, site_vz=0.3, root_vz=0.0, n=None):
    """Fake env: one command axis (x), forward speed ``vx``, wheel forces [B, 4, 3]."""
    cmd_x = torch.as_tensor(cmd_x, dtype=torch.float32)
    b = cmd_x.numel() if n is None else n
    cmd = torch.zeros(b, 3)
    cmd[:, 0] = cmd_x
    vel_b = torch.zeros(b, 3)
    vel_b[:, 0] = torch.as_tensor(vx, dtype=torch.float32)
    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=vel_b,
        root_link_lin_vel_w=torch.tensor([[0.0, 0.0, root_vz]] * b),
        site_lin_vel_w=torch.tensor([[[0.0, 0.0, site_vz]] * 4] * b),
    ))
    scene = _Scene(robot=robot, wheels=SimpleNamespace(data=SimpleNamespace(force=force)))
    return SimpleNamespace(
        num_envs=b, device="cpu", step_dt=DT, scene=scene,
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
    )


def _face(b):  # every wheel pushing a vertical face
    f = torch.zeros(b, 4, 3)
    f[..., 0] = 50.0
    f[..., 2] = 10.0
    return f


def _ground(b):  # every wheel loaded vertically
    f = torch.zeros(b, 4, 3)
    f[..., 2] = 60.0
    return f


ASSET = SimpleNamespace(name="robot", site_ids=slice(None))


def _call(term, env):
    return term(env, sensor_name="wheels", asset_cfg=ASSET, command_name="twist")


def test_lift_pays_at_a_face_while_losing_speed_with_no_ceiling():
    # 4.5 m/s command, robot dropped to 2.0 m/s (deficit 0.56 > 0.4): the old
    # bar (max 1.5 m/s) would not pay; this one does, once the speed is falling.
    env = _env([4.5], [4.5], _face(1))
    term = osp.lift_limb_on_face_impact(None, env)
    _call(term, env)
    env.scene["robot"].data.root_link_lin_vel_b[0, 0] = 2.0
    r = _call(term, env)
    assert float(r[0]) > 0.0


def test_lift_ignores_the_run_up_after_a_fresh_command():
    # Fresh 4.5 m/s command, robot accelerating 1.0 -> 2.0 m/s in 0.1 s:
    # deficit is large but it is speeding up, so no pay even at a face.
    env = _env([4.5], [1.0], _face(1))
    term = osp.lift_limb_on_face_impact(None, env)
    out = []
    for v in (1.0, 1.25, 1.5, 1.75, 2.0):
        env.scene["robot"].data.root_link_lin_vel_b[0, 0] = v
        out.append(float(_call(term, env)[0]))
    assert out[-1] == 0.0


def test_lift_pays_when_stuck_against_a_face():
    env = _env([3.0], [0.1], _face(1))
    term = osp.lift_limb_on_face_impact(None, env)
    for _ in range(5):
        r = _call(term, env)
    assert float(r[0]) > 0.0


def test_lift_never_pays_on_flat_ground_or_on_track():
    env = _env([4.5, 4.5], [1.0, 4.4], torch.cat([_ground(1), _face(1)]))
    term = osp.lift_limb_on_face_impact(None, env)
    for _ in range(5):
        r = _call(term, env)
    assert float(r[0]) == 0.0  # no face contact
    assert float(r[1]) == 0.0  # face contact but on speed


def test_face_metrics():
    env = _env([4.0, 4.0], [2.0, 2.0], torch.cat([_face(1), _ground(1)]))
    fc = osp.face_contact(env, sensor_name="wheels")
    fd = osp.face_speed_deficit(env, sensor_name="wheels")
    assert fc.tolist() == [1.0, 0.0]
    assert abs(float(fd[0]) - 0.5) < 1e-6 and float(fd[1]) == 0.0


def _cur_env(levels, types, step):
    names = {"flat": 0, "stairs": 1, "curb_rings": 2, "blocks": 3}
    table = torch.full((4, 2), float("inf"))
    table[1, 0] = 2.0
    table[2, 0] = table[3, 0] = 3.0
    terrain = SimpleNamespace(
        terrain_types=torch.tensor(types),
        terrain_levels=torch.tensor(levels),
        cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=dict.fromkeys(names))),
    )
    term = SimpleNamespace(_terrain_cap_table=lambda: table)
    return SimpleNamespace(
        scene=SimpleNamespace(terrain=terrain), common_step_counter=step,
        command_manager=SimpleNamespace(get_term=lambda name: term),
    ), table


def _cur(env):
    return osp.obstacle_speed_cap_from_levels(env, torch.arange(4), "twist", cooldown_steps=100)


def test_cap_rises_while_level_held_and_only_after_cooldown():
    env, table = _cur_env([0, 0, 8, 8], [0, 1, 2, 3], step=0)
    assert float(_cur(env)["cap"]) == 3.0           # first call: start value, no change
    env.common_step_counter = 50
    assert float(_cur(env)["cap"]) == 3.0           # inside cooldown
    env.common_step_counter = 100
    out = _cur(env)
    assert float(out["cap"]) == 3.25
    assert float(table[2, 0]) == 3.25 and float(table[3, 0]) == 3.25
    assert float(table[1, 0]) == 2.0                 # stairs untouched
    for k in range(2, 20):
        env.common_step_counter = 100 * k
        _cur(env)
    assert float(table[2, 0]) == 4.5                 # capped at cap_max


def test_cap_falls_when_level_lost_but_not_below_start():
    env, table = _cur_env([0, 0, 8, 8], [0, 1, 2, 3], step=0)
    _cur(env)
    env.common_step_counter = 100
    _cur(env)                                         # 3.25
    env.scene.terrain.terrain_levels = torch.tensor([0, 0, 3, 3])
    env.common_step_counter = 200
    assert float(_cur(env)["cap"]) == 3.0
    env.common_step_counter = 300
    assert float(_cur(env)["cap"]) == 3.0             # floor at cap_start
    env.scene.terrain.terrain_levels = torch.tensor([0, 0, 6, 6])
    env.common_step_counter = 400
    assert float(_cur(env)["cap"]) == 3.0             # between bars: hold
