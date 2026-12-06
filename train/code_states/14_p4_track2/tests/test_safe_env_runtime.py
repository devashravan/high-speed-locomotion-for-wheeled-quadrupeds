"""Phase3-Safe on a real (small) env: the training `self_contact` sensor sees every robot-robot
contact (random leg poses on the compiled model), a self-colliding pose ends the episode, the
payload-corner draw puts 8-12 kg at the envelope's corners, and the 2 m drop column steps."""
from __future__ import annotations

import warnings

import mujoco
import numpy as np
import pytest
import torch
from mjlab.tasks.velocity import mdp as mjlab_mdp

N = 16


@pytest.fixture(scope="module")
def safe_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_safe_env_cfg import (
        dhav1w_phase3_safe_env_cfg,
    )

    cfg = dhav1w_phase3_safe_env_cfg(stage=5)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def _robot_contact_poses(m, n_poses=1500, seed=0):
    """(qpos of leg hinges, robot-robot contact pairs) for random leg poses, base in the air."""
    d = mujoco.MjData(m)
    fj = [i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE][0]
    legs = [i for i in range(m.njnt)
            if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE and "wheel" not in m.joint(i).name]
    root = m.body_rootid[m.jnt_bodyid[fj]]
    robot = {b for b in range(m.nbody) if m.body_rootid[b] == root}
    sens = [i for i in range(m.nsensor) if m.sensor(i).name.startswith("self_contact")
            and m.sensor(i).name.endswith("_found")]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_poses):
        mujoco.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[fj] + 2] = 1.0
        q = {j: rng.uniform(*m.jnt_range[j]) for j in legs}
        for j, v in q.items():
            d.qpos[m.jnt_qposadr[j]] = v
        mujoco.mj_forward(m, d)
        pairs = [(c.geom1, c.geom2) for c in d.contact[: d.ncon]
                 if m.geom_bodyid[c.geom1] in robot and m.geom_bodyid[c.geom2] in robot]
        found = sum(d.sensordata[m.sensor_adr[i]] for i in sens)
        out.append((q, pairs, found))
    return out


def test_self_contact_sensor_sees_every_robot_contact(safe_env):
    poses = _robot_contact_poses(safe_env.sim._mj_model)
    hit = [p for p in poses if p[1]]
    assert len(hit) > 100                                   # the search does find self-contacts
    assert all(found > 0 for _, pairs, found in poses if pairs)
    assert all(found == 0 for _, pairs, found in poses if not pairs)


def test_a_self_colliding_pose_ends_the_episode(safe_env):
    env = safe_env
    m = env.sim._mj_model
    q, _, _ = next(p for p in _robot_contact_poses(m) if p[1])
    robot = env.scene["robot"]
    names = robot.joint_names
    pos = robot.data.joint_pos.clone()
    for j, v in q.items():
        jn = m.joint(j).name.split("/")[-1]
        pos[:, names.index(jn)] = float(v)
    robot.write_joint_state_to_sim(pos, torch.zeros_like(pos))
    env.sim.forward()
    env.scene.update(env.physics_dt)
    assert mjlab_mdp.illegal_contact(env, sensor_name="self_contact", force_threshold=0.0).all()


def test_payload_corner_draw(safe_env):
    env = safe_env
    term = env.event_manager.get_term_cfg("base_inertia")
    params = {**term.params, "corner_frac": 1.0, "zero_frac": 0.0}
    ids = torch.arange(env.num_envs, device=env.device)
    term.func(env, ids, **params)
    robot = env.scene["robot"]
    b = robot.body_names.index("base")
    bid = robot.indexing.body_ids[b]
    mass = env.sim.model.body_mass[:, bid]
    ipos = env.sim.model.body_ipos[:, bid]
    m0 = 8.07906075
    assert torch.all(mass > m0 + 7.9) and torch.all(mass < m0 + 12.1), mass
    shift = ipos - torch.tensor([0.0, 0.0, -0.011647], device=ipos.device)
    assert torch.all(shift[:, :2].abs() > 0.034) and torch.all(shift[:, :2].abs() < 0.043)
    assert torch.all(shift[:, 2] > 0.074) and torch.all(shift[:, 2] < 0.092)
    signs = {(int(torch.sign(s[0])), int(torch.sign(s[1]))) for s in shift}
    assert signs == {(1, 1), (1, -1), (-1, 1), (-1, -1)}


def test_drop_column_exists_and_steps_finite(safe_env):
    env = safe_env
    names = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    assert (env.scene.terrain.terrain_types.long() == names.index("drop2m")).any()
    act_dim = env.action_manager.total_action_dim
    env.reset()
    for _ in range(10):
        _, rew, *_ = env.step(0.3 * torch.randn(env.num_envs, act_dim, device=env.device))
        assert torch.isfinite(rew).all()
