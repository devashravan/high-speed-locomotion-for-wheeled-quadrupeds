"""Phase16f checks (CPU, no simulation): config, wheel cap / limit, speed bounds, height floor.

    python scripts/test_phase16f.py

1. The Phase16f env / runner configs build: wheel cap 39.5 rad/s (<= 40) in the actor, wheel cost
   from 38, CaT 39 -> 40, wheel limit penalty; rough + launch lanes; height floor; per-tile speed
   ceilings (blocks / steps 3, other rough tiles 3.5); flat payload 0.35; 800 iterations.
2. ``wheel_limit16f``: 0 at 39.5 rad/s, 1 per wheel at 40.
3. ``_apply_bounds``: a warm start's 4.5 m/s steps limit drops to its 3.0 ceiling, blocks floored at 3.
4. ``height_floor16f``: 0 at 0.44 m, positive at 0.30 m, 3x right after a launch.
Prints PASS as the last line.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def check_cfg() -> None:
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16b_env_cfg import WHEEL_SCALE
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import phase3_stage
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16f_env_cfg import dhav1w_phase16f_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16f_rl_cfg import dhav1w_phase16f_runner_cfg

    cfg = dhav1w_phase16f_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    assert R["wheel_overspeed"].params["soft"] == 38.0
    assert R["wheel_cat"].params["hard"] == 39.0 and R["wheel_cat"].params["span"] == 1.0
    assert R["wheel_limit"].weight == -10.0 and R["height_floor"].weight == -4.0
    tw = cfg.commands["twist"]
    assert type(tw).__name__ == "Phase16fVelocityCommandCfg" and tw.rel_rough_envs == 0.6 and tw.rel_launch_envs == 0.25
    assert tw.rel_line_envs == 0.5 and tw.rel_back_envs == 0.08          # Phase16d lanes kept
    sp = cfg.curriculum["speed_levels"].params
    assert cfg.curriculum["speed_levels"].func.__name__ == "speed_cells16f"
    assert sp["ceiling_by_terrain"]["blocks"] == 3.0 and sp["ceiling_by_terrain"]["steps"] == 3.0
    assert sp["ceiling_by_terrain"]["rubble"] == 3.5 and sp["floor_by_terrain"]["blocks"] == 3.0
    assert cfg.events["sweep_payload"].params["prob_by_terrain"]["flat"] == 0.35
    assert R["gait_imitation"].func.__name__ == "gait_imitation16e"     # Phase16e kept
    rl = dhav1w_phase16f_runner_cfg(stage=phase3_stage())
    cap = rl.actor.wheel_cap * WHEEL_SCALE
    assert abs(cap - 39.5) < 1e-6 and cap <= 40.0, cap
    assert rl.max_iterations == int(os.environ.get("XT16F_ITERS", 800))
    assert rl.actor.class_name.endswith("BackWalkCapMirrorModel")
    print(f"[16f] config ok: {len(R)} terms, wheel cap {cap:.1f} rad/s, ceilings {sp['ceiling_by_terrain']}, "
          f"{rl.max_iterations} iterations")


def check_wheel_limit() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16f import wheel_limit16f

    w = torch.tensor([[39.5, 39.5, -39.5, 30.0], [40.0, 40.0, -40.0, 40.0]])
    robot = SimpleNamespace(data=SimpleNamespace(joint_vel=w))
    env = SimpleNamespace(scene={"robot": robot})
    p = wheel_limit16f(env, SimpleNamespace(name="robot", joint_ids=slice(None)))
    assert abs(float(p[0])) < 1e-6 and abs(float(p[1]) - 4.0) < 1e-5, p
    print(f"[16f] wheel limit ok: {p.tolist()} (39.5 -> 0, four wheels at 40 -> 4)")


def check_bounds() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16f import _apply_bounds

    env = SimpleNamespace(_xt_speed_grid=[6.25, 0.8, 4.5, 4.0])
    ch = _apply_bounds(env, ["flat", "blocks", "steps", "rubble"], {"blocks": 3.0},
                       {"blocks": 3.0, "steps": 3.0, "rubble": 3.5})
    assert ch and env._xt_speed_grid == [6.25, 3.0, 3.0, 3.5], env._xt_speed_grid
    print(f"[16f] bounds ok: {env._xt_speed_grid}")


def check_floor() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16f import height_floor16f

    h = torch.tensor([[0.44], [0.30], [0.30]])
    t = torch.tensor([10.0, 10.0, 0.5])
    env = SimpleNamespace(
        scene={"base_clearance": SimpleNamespace(data=SimpleNamespace(heights=h)),
               "robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * 3)))},
        command_manager=SimpleNamespace(get_term=lambda n: SimpleNamespace(since_launch=lambda: t)))
    p = height_floor16f(env)
    assert float(p[0]) == 0.0 and float(p[1]) > 1.5 and abs(float(p[2]) - 3 * float(p[1])) < 1e-5, p
    print(f"[16f] height floor ok: {[round(x, 2) for x in p.tolist()]} (0.44 m, 0.30 m, 0.30 m just after a launch)")


if __name__ == "__main__":
    check_cfg()
    check_wheel_limit()
    check_bounds()
    check_floor()
    print("PASS")
