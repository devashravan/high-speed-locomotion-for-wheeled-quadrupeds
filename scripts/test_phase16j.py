"""Phase16j checks (CPU, no simulation): config, the three new terms and the anchor masks.

    python scripts/test_phase16j.py

1. Config: 16i's terms kept (stride reference, wheel share, quiet legs, surface level); prerun_level,
   turn_lift, turn_smooth on; leg torque reserve -2 from 85 %; flat cap 6.5 -> 7.0 in 0.1 m/s steps;
   longer standing hold before the launch; runner = DualAnchorPPO, 2500 iterations.
2. ``prerun_level16j``: 10 deg nose-down while standing costs, level costs nothing, 10 deg while
   running (after the launch window) is not this term's business.
3. ``turn_lift16j``: a wheel 6 cm up in a spot turn pays, the same lift running straight does not,
   wheels on the ground pay nothing.
4. ``turn_smooth16j``: a jerky stepping pattern in a turn costs more than a smooth one.
5. Anchor masks: the high-speed leg teacher only at >= 4 m/s command, already >= 3 m/s, straight;
   the low-speed teacher only walking / rolling straight below 3 m/s at speed.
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
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16j_env_cfg import dhav1w_phase16j_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16j_rl_cfg import dhav1w_phase16j_runner_cfg

    cfg = dhav1w_phase16j_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    for k in ("gait_ref16i", "wheel_share", "leg_quiet", "surface_level", "launch_damp"):
        assert R[k].weight != 0.0, k
    assert R["ride_cap"].weight < 0 and R["ride_cap"].params["h_max"] == 0.45 and R["run_bounce"].weight < 0
    for k in ("prerun_level", "turn_lift", "turn_smooth"):
        assert k in R, k
    assert R["prerun_level"].weight < 0 and R["turn_lift"].weight > 0 and R["turn_smooth"].weight < 0
    assert R["leg_torque_reserve"].weight <= -2.0 and R["leg_torque_reserve"].params["u0"] <= 0.85
    sp = cfg.curriculum["speed_levels"].params
    assert sp["x_max_by_terrain"] == {"*": 7.0} and sp["floor_by_terrain"]["flat"] == 6.5
    assert sp["seed_by_terrain"]["flat"] == 6.5 and sp["ceiling_by_terrain"]["flat"] == 7.0 and sp["step_up"] <= 0.1
    assert cfg.commands["twist"].honest_vx_max == 7.0 and cfg.commands["twist"].launch_hold_s[1] >= 2.0
    rl = dhav1w_phase16j_runner_cfg(stage=phase3_stage())
    assert rl.algorithm.class_name.endswith("DualAnchorPPO") and rl.experiment_name.endswith("phase16j")
    print(f"[16j] config ok: {len(R)} terms, flat cap 6.5 -> 7.0 (+{sp['step_up']}), torque reserve "
          f"{R['leg_torque_reserve'].weight} from {R['leg_torque_reserve'].params['u0']}, {rl.max_iterations} iterations")


def _quat_pitch(deg):
    a = math.radians(deg)
    return [math.cos(a / 2), 0.0, math.sin(a / 2), 0.0]


def check_level() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16j import prerun_level16j

    a = math.radians(10.0)
    g = torch.tensor([[math.sin(a), 0, -math.cos(a)], [0.0, 0, -1.0], [math.sin(a), 0, -math.cos(a)]])
    t = torch.tensor([1e3, 1e3, 5.0])
    cmd = torch.tensor([[0.0, 0, 0], [0.0, 0, 0], [5.0, 0, 0]])
    env = SimpleNamespace(num_envs=3, device="cpu",
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=g))},
                          command_manager=SimpleNamespace(get_term=lambda k: SimpleNamespace(since_launch=lambda: t),
                                                          get_command=lambda k: cmd))
    p = prerun_level16j(env)
    assert float(p[0]) > 5.0 and float(p[1]) == 0.0 and float(p[2]) == 0.0, p
    print(f"[16j] pre-run level ok: {[round(x, 2) for x in p.tolist()]} (10 deg nose-down standing, level, 10 deg running)")


def check_lift() -> None:
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from xterra_loco.mjlab.tasks.velocity.mdp.phase16j import turn_lift16j

    z = torch.tensor([[0.15, 0.086, 0.086, 0.15], [0.15, 0.086, 0.086, 0.15], [0.086] * 4])
    pos = torch.zeros(3, 4, 3)
    pos[..., 2] = z
    air = torch.tensor([[0.1, 0, 0, 0.1], [0.1, 0, 0, 0.1], [0.0] * 4])
    cmd = torch.tensor([[0.0, 0, 1.5], [3.0, 0, 0], [0.0, 0, 1.5]])
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(body_link_pos_w=pos)),
                                 "wheels_ground_contact": SimpleNamespace(data=SimpleNamespace(current_air_time=air))},
                          command_manager=SimpleNamespace(get_command=lambda k: cmd))
    cfg = SceneEntityCfg("robot")
    cfg.body_ids = slice(None)
    p = turn_lift16j(env, wheel_cfg=cfg)
    assert float(p[0]) == 0.5 and float(p[1]) == 0.0 and float(p[2]) == 0.0, p
    print(f"[16j] turn lift ok: {[round(x, 2) for x in p.tolist()]} (two wheels 6 cm up turning, same running straight, all down)")


def check_smooth() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16j import turn_smooth16j

    def run(seq):
        raw = torch.zeros(1, 3)
        terms = {k: SimpleNamespace(raw_action=raw, _scale=torch.tensor([[0.125, 0.25, 0.25]]))
                 for k in ("Pos_FL", "Pos_FR", "Pos_RL", "Pos_RR")}
        env = SimpleNamespace(num_envs=1, device="cpu", episode_length_buf=torch.tensor([10]),
                              action_manager=SimpleNamespace(get_term=lambda k: terms[k]),
                              command_manager=SimpleNamespace(get_command=lambda k: torch.tensor([[0.0, 0, 1.5]])))
        tot = 0.0
        for v in seq:
            raw[0, 1] = v
            tot += float(turn_smooth16j(env)[0])
        return tot

    k = range(60)
    smooth = run([0.8 * math.sin(2 * math.pi * 2.5 * i * 0.02) for i in k])
    jerky = run([0.8 * (1 if (i // 4) % 2 else -1) for i in k])
    assert jerky > 5 * smooth, (smooth, jerky)
    print(f"[16j] turn smooth ok: sine stepping {smooth:.1f}, square stepping {jerky:.1f}")


def check_ride() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16j import ride_cap16j, run_bounce16j

    h = torch.tensor([0.48, 0.44, 0.48, 0.48]).unsqueeze(1).repeat(1, 5)
    cmd = torch.tensor([[6.0, 0, 0], [6.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]])
    vz = torch.tensor([[0, 0, 0.3], [0, 0, 0.0], [0, 0, 0.3], [0, 0, 0.3]])
    robot = SimpleNamespace(data=SimpleNamespace(projected_gravity_b=torch.tensor([[0, 0, -1.0]] * 4),
                                                 root_link_lin_vel_w=vz))
    env = SimpleNamespace(scene={"base_clearance": SimpleNamespace(data=SimpleNamespace(heights=h)), "robot": robot},
                          command_manager=SimpleNamespace(get_command=lambda k: cmd))
    p, b = ride_cap16j(env, smooth_only=False), run_bounce16j(env)
    assert float(p[0]) > 2.0 and float(p[1]) == 0.0 and float(p[2]) == 0.0 and float(p[3]) == 0.0, p
    assert float(b[0]) > 2.0 and float(b[1]) == 0.0 and float(b[2]) == 0.0, b
    print(f"[16j] ride cap ok: {[round(x, 2) for x in p.tolist()]} (48 cm at 6 m/s, 44 cm at 6, 48 standing, 48 at 1 m/s); "
          f"bounce {[round(x, 2) for x in b.tolist()]}")


def check_masks() -> None:
    from xterra_loco.mjlab.rl.phase16j_model import hi_mask16j, lo_mask16j

    vx = torch.tensor([6.0, 6.0, 6.0, 3.0, 2.0, 2.0, 0.0, 2.0])
    wz = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.5, 0.0])
    vh = torch.tensor([5.0, 0.5, 5.0, 3.0, 1.9, 0.3, 0.0, 1.9])
    hi, lo = hi_mask16j(vx, wz, vh), lo_mask16j(vx, wz, vh)
    assert hi.tolist()[:4] == [1.0, 0.0, 0.0, 0.0], hi
    assert lo.tolist() == [0, 0, 0, 1, 1, 0, 0, 1], lo
    print(f"[16j] anchor masks ok: high {hi.tolist()}, low {lo.tolist()} "
          "(6 running, 6 launching, 6 turning, 3, 2, 2 launching, spot turn, 2)")


if __name__ == "__main__":
    check_cfg()
    check_level()
    check_lift()
    check_smooth()
    check_ride()
    check_masks()
    print("PASS")
