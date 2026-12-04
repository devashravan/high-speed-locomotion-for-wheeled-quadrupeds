"""Phase4-Track2 on a real (small) env: a robot past the edge of the world ends its episode as a
timeout (not as a termination, which the curricula count as a fall), the fore-aft clearance term
is 0 in the standing stance, and the env steps finite."""
from __future__ import annotations

import warnings

import pytest
import torch

N = 16


@pytest.fixture(scope="module")
def track2_env():
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_track2_env_cfg import dhav1w_phase4_track2_env_cfg

    cfg = dhav1w_phase4_track2_env_cfg(stage=5)
    cfg.scene.num_envs = N
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.events.pop("push_force", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with warnings.catch_warnings():
        for msg in ("Entity 'robot' has", "Attach conflict"):
            warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    yield env
    env.close()


def test_fore_aft_clearance_is_zero_in_the_stance_and_stepping_is_finite(track2_env):
    env = track2_env
    term = env.reward_manager.get_term_cfg("wheel_clearance_fore_aft")
    assert torch.all(term.func(env, **term.params) == 0.0)
    act_dim = env.action_manager.total_action_dim
    for _ in range(5):
        _, rew, *_ = env.step(torch.zeros(env.num_envs, act_dim, device=env.device))
        assert torch.isfinite(rew).all()


def test_a_robot_past_the_edge_of_the_world_times_out_instead_of_falling(track2_env):
    env = track2_env
    env.reset()
    robot = env.scene["robot"]
    gen = env.cfg.scene.terrain.terrain_generator
    half_y = len(gen.sub_terrains) * gen.size[1] / 2 + gen.border_width      # 110 m
    pose = torch.cat((robot.data.root_link_pos_w, robot.data.root_link_quat_w), dim=1).clone()
    pose[0, 1] = half_y - 1.0                    # 1 m inside the apron's outer edge, standing
    pose[1, 1] = half_y - 5.0                    # still well on the apron
    robot.write_root_link_pose_to_sim(pose)
    act_dim = env.action_manager.total_action_dim
    env.step(torch.zeros(env.num_envs, act_dim, device=env.device))
    tm = env.termination_manager
    assert bool(tm.get_term("out_of_bounds")[0]) and not bool(tm.get_term("out_of_bounds")[1])
    assert bool(tm.time_outs[0]) and not bool(tm.terminated[0])
    assert not bool(tm.time_outs[1])
