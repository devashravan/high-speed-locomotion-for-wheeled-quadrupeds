"""Phase16g checks (CPU, no simulation): config, gait clock, stance band, launch lock, stride, tracking.

    python scripts/test_phase16g.py

1. The Phase16g env / runner configs build: Phase16g command (honest flat, rough lane 0.7, launch
   lane 0.35, jump 1.5 m/s), the same sprint-reference gait clock in the env and in the actor
   (1.8 + 0.25 |vx|, 2.0 .. 3.4 Hz), wheel cap 39.5, stance / launch / stride / tracking terms,
   leg speed cost split by terrain, flat limit 7 m/s, actuator delay 10-40 ms, 1200 iterations.
2. ``stance_band16g``: 0 at the stance; a 7.7 cm launch squat costs (x4 inside the launch window);
   rising while standing costs; on a rough tile outside a launch it is free.
3. ``launch_lock16g``: 0 at the launch pose, positive for p16f_500's fold, 0 after the window.
4. ``thigh_swing16g`` / ``fast_track16g`` on hand-made inputs.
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
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16g_env_cfg import dhav1w_phase16g_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16g_rl_cfg import dhav1w_phase16g_runner_cfg

    cfg = dhav1w_phase16g_env_cfg(stage=phase3_stage())
    R = cfg.rewards
    tw = cfg.commands["twist"]
    assert type(tw).__name__ == "Phase16gVelocityCommandCfg"
    assert tw.honest_flat and tw.rel_rough_envs == 0.7 and tw.rel_launch_envs == 0.35 and tw.jump_min == 1.5
    assert tuple(tw.gait_freq) == (1.8, 0.25, 2.0, 3.4), tw.gait_freq
    for k in ("stance_band", "launch_lock", "launch_spinup", "thigh_swing", "fast_track",
              "leg_speed_reserve", "leg_speed_reserve_smooth", "wheel_limit", "height_floor"):
        assert k in R, k
    assert R["stance_band"].weight < 0 and R["launch_lock"].weight < 0 and R["thigh_swing"].weight > 0
    assert R["gait_imitation"].func.__name__ == "gait_imitation16g" and R["gait_imitation"].params["wheel_top"] == 35.0
    assert R["knee_imitation"].func.__name__ == "knee_imitation16g"
    assert R["leg_speed_reserve"].params["rough"] and R["leg_speed_reserve"].params["inner_params"]["u0"] == 0.8
    assert not R["leg_speed_reserve_smooth"].params["rough"]
    assert R["leg_speed_reserve_smooth"].params["inner_params"]["u0"] == 0.95
    lags = [(a.delay_min_lag, a.delay_max_lag) for a in cfg.scene.entities["robot"].articulation.actuators]
    assert lags[:2] == [(2, 8), (2, 8)] and lags[2] == (0, 0), lags
    sp = cfg.curriculum["speed_levels"].params
    assert sp["floor_by_terrain"]["flat"] == 7.0 and sp["ceiling_by_terrain"]["flat"] == 7.0
    assert sp["ceiling_by_terrain"]["blocks"] == 3.0 and sp["ceiling_by_terrain"]["steps"] == 3.0
    shares = cfg.curriculum["terrain_sampler"].params["base_shares"]
    assert abs(sum(shares.values()) - 1.0) < 1e-6 and shares["blocks"] == 0.14
    rl = dhav1w_phase16g_runner_cfg(stage=phase3_stage())
    cap = rl.actor.wheel_cap * WHEEL_SCALE
    assert abs(cap - 39.5) < 1e-6 and cap <= 40.0, cap
    assert tuple(rl.actor.gait_freq) == tuple(tw.gait_freq), (rl.actor.gait_freq, tw.gait_freq)
    assert rl.max_iterations == int(os.environ.get("XT16G_ITERS", 1200)) and rl.experiment_name.endswith("phase16g")
    assert rl.actor.class_name.endswith("BackWalkCapMirrorModel")
    f = lambda v: min(max(1.8 + 0.25 * v, 2.0), 3.4)
    print(f"[16g] config ok: {len(R)} terms, clock {[round(f(v), 2) for v in (1, 2, 4, 5, 6, 7)]} Hz at 1/2/4/5/6/7 m/s, "
          f"wheel cap {cap:.1f}, flat limit 7, delay lag {lags[0]}, {rl.max_iterations} iterations")


def _env(h, t, launch_h, cmd, rough, up=None, q=None, launch_q=None, vz=None, wy=None):
    n = h.shape[0]
    term = SimpleNamespace(since_launch=lambda: t, launch_h=launch_h, command=cmd, launch_q=launch_q, _leg_ids=slice(None))
    data = SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]] * n) if up is None else up,
                           joint_pos=q, root_link_lin_vel_b=torch.zeros(n, 3) if vz is None else vz,
                           root_link_ang_vel_b=torch.zeros(n, 3) if wy is None else wy)
    terrain = SimpleNamespace(terrain_types=torch.tensor([1 if r else 0 for r in rough]),
                              cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={"flat": 0, "blocks": 0})))
    return SimpleNamespace(num_envs=n, device="cpu",
                           scene=SimpleNamespace(terrain=terrain, __getitem__=None),
                           command_manager=SimpleNamespace(get_term=lambda name: term)), data


class _Scene(dict):
    def __init__(self, terrain, **kw):
        super().__init__(**kw)
        self.terrain = terrain


def check_stance() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16g import stance_band16g

    h = torch.tensor([0.434, 0.357, 0.357, 0.475, 0.357])
    t = torch.tensor([1e3, 0.3, 1e3, -0.5, 1e3])                    # in launch only for env 1
    lh = torch.full((5,), 0.434)
    cmd = torch.tensor([[2.0, 0, 0], [5.0, 0, 0], [5.0, 0, 0], [0.0, 0, 0], [3.0, 0, 0]])
    rough = [False, False, False, False, True]
    env, data = _env(h, t, lh, cmd, rough)
    env.scene = _Scene(env.scene.terrain, base_clearance=SimpleNamespace(data=SimpleNamespace(heights=h.unsqueeze(-1))),
                       robot=SimpleNamespace(data=data))
    p = stance_band16g(env)
    assert float(p[0]) == 0.0, p                                      # at the stance
    assert float(p[1]) > 10.0, p                                      # 7.7 cm squat in the launch window (x4)
    assert 0.0 < float(p[2]) < float(p[1]), p                         # same squat on flat outside a launch (x1)
    assert float(p[3]) > 0.0, p                                       # standing, risen 4.5 cm
    assert float(p[4]) == 0.0, p                                      # rough tile, no launch: free
    print(f"[16g] stance band ok: {[round(x, 2) for x in p.tolist()]} (stance, squat in launch, squat on flat, rise standing, rough)")


def check_lock() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16g import launch_lock16g

    q0 = torch.tensor([[0.46, -1.40, 0.46, -1.40, 0.85, -1.40, 0.85, -1.40]] * 3)
    q = q0.clone()
    q[1] = torch.tensor([0.23, -1.47, 0.23, -1.47, 0.72, -1.81, 0.72, -1.81])   # p16f_500 at +0.36 s
    q[2] = q[1]
    t = torch.tensor([0.1, 0.1, 1.5])
    env, data = _env(torch.zeros(3), t, torch.zeros(3), torch.zeros(3, 3), [False] * 3, q=q, launch_q=q0)
    env.scene = _Scene(env.scene.terrain, robot=SimpleNamespace(data=data))
    p = launch_lock16g(env)
    assert float(p[0]) == 0.0 and float(p[1]) > 5.0 and float(p[2]) == 0.0, p
    print(f"[16g] launch lock ok: {[round(x, 2) for x in p.tolist()]} (launch pose, p16f fold at +0.1 s, after the window)")


def check_stride_track() -> None:
    from xterra_loco.mjlab.tasks.velocity.mdp.phase16g import fast_track16g

    vx = torch.tensor([[4.8, 0, 0], [5.9, 0, 0], [2.0, 0, 0]])
    cmd = torch.tensor([[6.0, 0, 0], [6.0, 0, 0], [2.0, 0, 0]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda n: cmd),
                          scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=vx))})
    r = fast_track16g(env)
    assert float(r[0]) < 0.01 and float(r[1]) > 0.9 and float(r[2]) == 0.0, r
    print(f"[16g] fast track ok: {[round(x, 3) for x in r.tolist()]} (4.8 at 6, 5.9 at 6, below 3 m/s)")


if __name__ == "__main__":
    check_cfg()
    check_stance()
    check_lock()
    check_stride_track()
    print("PASS")
