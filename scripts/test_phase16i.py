"""Phase16i checks (CPU, no simulation): config and the five new terms.

    python scripts/test_phase16i.py

1. Config: 16h's gait_ref, launch_lock and body_level off; gait_ref16i, wheel_share, launch_damp,
   leg_quiet, surface_level on; stand lock lighter; runner = 16h's network, no teacher by default,
   lr 3e-5, 1500 iterations; flat speed cap 6.5, exam may raise it to 7.5.
2. ``gait_ref16i``: a driven walking trot at 1 m/s pays, still legs at 2 m/s do not, a turn on the
   spot (wz 1.5) asks for a stride, standing still asks nothing.
3. ``wheel_share16i``: rolling 1 m/s on wheels alone (11.6 rad/s) costs, 60 % rolling does not,
   spinning wheels in a spot turn cost, 5 m/s is free.
4. ``leg_quiet16i``: a calf target jump on the first step before the run costs, a slow ramp costs
   little, the same jump 0.5 s into the run is free.
5. ``surface_level16i``: level trunk on flat 0, 10 deg nose-down on flat > 0, trunk parallel to a
   10 deg slope 0.
Prints PASS as the last line.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def check_cfg() -> None:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import phase3_stage
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16i_env_cfg import dhav1w_phase16i_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16i_rl_cfg import dhav1w_phase16i_runner_cfg

    cfg = dhav1w_phase16i_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    for k in ("gait_ref", "launch_lock", "body_level"):
        assert R[k].weight == 0.0, k
    for k in ("gait_ref16i", "wheel_share", "launch_damp", "leg_quiet", "surface_level"):
        assert k in R, k
    assert R["gait_ref16i"].weight > 0 and R["wheel_share"].weight < 0 and R["surface_level"].weight < 0
    assert R["stance_band"].params["launch_gain"] <= 2.0 and R["stand_lock"].weight > -2.0
    assert cfg.observations["actor"].history_length == 6
    sp = cfg.curriculum["speed_levels"].params
    assert sp["x_max_by_terrain"] == {"*": 7.5} and sp["floor_by_terrain"]["flat"] == 6.5
    assert sp["seed_by_terrain"]["flat"] == 6.5 and sp["ceiling_by_terrain"]["flat"] == 7.5
    assert cfg.commands["twist"].honest_vx_max == 7.5
    rl = dhav1w_phase16i_runner_cfg(stage=phase3_stage())
    assert rl.actor.class_name.endswith("MirrorCapEstimatorModel") and rl.algorithm.class_name.endswith("AnchorPPO")
    assert rl.algorithm.learning_rate > 1e-5 and rl.experiment_name.endswith("phase16i")
    print(f"[16i] config ok: {len(R)} terms, flat cap 6.5 -> up to 7.5 by the exam, lr {rl.algorithm.learning_rate:g}, teacher "
          f"'{rl.algorithm.teacher_path or 'none'}', {rl.max_iterations} iterations")


def _env(n, q_fn=None, cmd=None, wheel=None, dt=0.02):
    data = SimpleNamespace(joint_pos=torch.zeros(n, 8), joint_vel=wheel if wheel is not None else torch.zeros(n, 4))
    return SimpleNamespace(step_dt=dt, num_envs=n, device="cpu", episode_length_buf=torch.zeros(n, dtype=torch.long),
                           scene={"robot": SimpleNamespace(data=data)},
                           command_manager=SimpleNamespace(get_command=lambda name: cmd)), data


def check_gait() -> None:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16i import gait_ref16i

    n = 4
    cmd = torch.tensor([[1.0, 0, 0], [2.0, 0, 0], [0.0, 0, 1.5], [0.0, 0, 0]])
    amp = torch.tensor([[0.10, 0.10, 0.09, 0.09, 0.08, 0.08, 0.10, 0.10],   # walking trot (std x sqrt 2)
                        [0.007] * 8,                                       # p16h-like still legs at 2 m/s
                        [0.0] * 8, [0.0] * 8])
    env, data = _env(n, cmd=cmd)
    cfg = SceneEntityCfg("robot", joint_ids=slice(None))
    for k in range(250):
        data.joint_pos = amp * math.sin(2 * math.pi * 2.8 * k * 0.02)
        env.episode_length_buf = torch.full((n,), k + 2, dtype=torch.long)
        r = gait_ref16i(env, cfg)
    assert float(r[0]) > 0.8 and float(r[1]) < 0.35 and float(r[3]) == 0.0, r
    # spot turn: still legs earn little, a stride earns
    still = float(r[2])
    amp[2] = amp[0]
    env2, data2 = _env(n, cmd=cmd)
    for k in range(250):
        data2.joint_pos = amp * math.sin(2 * math.pi * 2.8 * k * 0.02)
        env2.episode_length_buf = torch.full((n,), k + 2, dtype=torch.long)
        r2 = gait_ref16i(env2, cfg)
    assert still < 0.35 and float(r2[2]) > 0.8, (still, r2)
    print(f"[16i] gait reference ok: trot at 1 m/s {float(r[0]):.2f}, still legs at 2 m/s {float(r[1]):.2f}, "
          f"spot turn still {still:.2f} / stepping {float(r2[2]):.2f}, standing {float(r[3]):.2f}")


def check_share() -> None:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16i import wheel_share16i

    cmd = torch.tensor([[1.0, 0, 0], [1.0, 0, 0], [0.0, 0, 1.5], [5.0, 0, 0]])
    w = torch.tensor([[11.6] * 4 + [0] * 0, [7.0] * 4, [8.0, -8.0, 8.0, -8.0], [38.0] * 4])
    env, _ = _env(4, cmd=cmd, wheel=w)
    p = wheel_share16i(env, SceneEntityCfg("robot", joint_ids=slice(None)))
    assert float(p[1]) == 0.0 and float(p[3]) == 0.0 and float(p[0]) > 0.0 and float(p[2]) > 1.0, p
    print(f"[16i] wheel share ok: {[round(x, 3) for x in p.tolist()]} (1 m/s all wheels, 1 m/s 60 % wheels, spot turn on wheels, 5 m/s)")


def check_quiet() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16i import leg_quiet16i

    n = 3
    raw = torch.zeros(n, 3)
    terms = {k: SimpleNamespace(raw_action=raw, _scale=torch.tensor([[0.125, 0.25, 0.25]]).repeat(n, 1))
             for k in ("Pos_FL", "Pos_FR", "Pos_RL", "Pos_RR")}
    t = torch.tensor([1e3, 1e3, 0.5])
    cmd = torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [5.0, 0, 0]])
    term = SimpleNamespace(since_launch=lambda: t)
    env = SimpleNamespace(num_envs=n, device="cpu", episode_length_buf=torch.ones(n, dtype=torch.long),
                          action_manager=SimpleNamespace(get_term=lambda k: terms[k]),
                          command_manager=SimpleNamespace(get_term=lambda k: term, get_command=lambda k: cmd))
    raw[:, 2] = torch.tensor([1.2, 0.04, 1.2])            # calf target +0.30 rad at once / +0.01 / running
    p = leg_quiet16i(env)
    assert float(p[0]) > 50.0 and float(p[1]) < 5.0 and float(p[2]) == 0.0, p
    print(f"[16i] leg quiet ok: {[round(x, 2) for x in p.tolist()]} (calf jump before the run, slow ramp, jump while running)")


def _level_env(quat, normal):
    rays = 6
    n = len(quat)
    sens = SimpleNamespace(normals_w=torch.tensor(normal).unsqueeze(1).repeat(1, rays, 1),
                           distances=torch.ones(n, rays))
    return SimpleNamespace(scene={"terrain_scan": SimpleNamespace(data=sens),
                                  "robot": SimpleNamespace(data=SimpleNamespace(root_link_quat_w=torch.tensor(quat)))})


def check_level() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16i import surface_level16i

    a = math.radians(10.0)
    q_pitch = [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]       # 10 deg about y
    n_slope = [math.sin(a), 0.0, math.cos(a)]                   # ground normal of a 10 deg slope (same tilt)
    env = _level_env([[1.0, 0, 0, 0], q_pitch, q_pitch], [[0, 0, 1.0], [0, 0, 1.0], n_slope])
    p = surface_level16i(env)
    assert float(p[0]) == 0.0 and float(p[1]) > 0.1 and float(p[2]) < 1e-4, p
    print(f"[16i] surface level ok: {[round(x, 3) for x in p.tolist()]} rad (level on flat, 10 deg tilt on flat, parallel to a 10 deg slope)")


if __name__ == "__main__":
    check_cfg()
    check_gait()
    check_share()
    check_quiet()
    check_level()
    print("PASS")
