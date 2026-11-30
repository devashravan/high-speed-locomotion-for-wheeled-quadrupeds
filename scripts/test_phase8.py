"""Phase8 checks on a live env (CPU is fine).

    python scripts/test_phase8.py
    python scripts/test_phase8.py --device cuda:0 --num_envs 64

1. leg kinematics: IK(FK(q)) = q; reference gait at zero stride = nominal pose;
   mirrored trot reference = reference half a cycle later
2. terrain-local cap: a robot on its spawn tile gets the spawn cell; off the grid -> border;
   target = min(command, local cap); lowering one cell lowers the target of robots on it
3. straight lane: exactly (vx, 0, 0), no heading controller
4. exam bookkeeping: overspeed is not a high-band error
5. new rewards finite and bounded; imitation schedule
6. exported TorchScript (own clock, Phase8 frequency) == model with the env clock
7. profile terrains: flush edges, heights in range
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FAIL: list[str] = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num_envs", type=int, default=52)
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()

    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl.phase7b_model import PhaseAdaptiveModel
    from xterra_loco.mjlab.rl.symmetry import mirror_actions
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase7_env_cfg import TARGET
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase8_env_cfg import EXAM_8, dhav1w_phase8_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase8_rl_cfg import dhav1w_phase8_runner_cfg
    from xterra_loco.mjlab.tasks.velocity.mdp import phase8 as p8
    from xterra_loco.mjlab.tasks.velocity.mdp.phase6_curriculums import exam_decision
    from xterra_loco.mjlab.terrains.profile_terrain import HfProfileTerrainCfg, profile_heights

    print("7. profile terrains")
    rng = np.random.default_rng(0)
    for kind, top in (("side_slope", 0.27 * 8.0 / 4.0 + 0.03), ("ridges", 0.11 + 0.02)):
        c = HfProfileTerrainCfg(kind=kind, size=(24.0, 24.0), slope_range=(0.03, 0.27),
                                noise_range=(0.0, 0.03 if kind == "side_slope" else 0.02))
        h = profile_heights(c, 1.0, rng)
        edge = max(abs(h[0]).max(), abs(h[-1]).max(), abs(h[:, 0]).max(), abs(h[:, -1]).max())
        check(edge < 1e-9 and float(np.abs(h).max()) <= top + 1e-6 and float(np.abs(h).max()) > 0.02,
              f"{kind}: flush edge, |h| max {np.abs(h).max():.3f} m")

    print("1. kinematics")
    th = torch.tensor([0.65, 0.87, 0.2, 1.2])
    ca = torch.tensor([-1.44, -1.375, -1.0, -2.0])
    x, z = p8.leg_fk(th, ca)
    th2, ca2 = p8.leg_ik(x, z)
    check(torch.allclose(th, th2, atol=1e-4) and torch.allclose(ca, ca2, atol=1e-4), "IK(FK(q)) == q")

    exam_decision(4.0, 0.2, 0.5, 0.01, **EXAM_8)

    cfg = dhav1w_phase8_env_cfg(stage=7)
    cfg.scene.num_envs = args.num_envs
    cfg.commands["twist"].rel_straight_envs = 0.5
    cfg.commands["twist"].rel_fullstick_envs = 0.3
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    twist = env.command_manager.get_term("twist")
    n_act = env.action_manager.total_action_dim
    names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
    check(len(names) == 13 and int(env.scene.terrain.terrain_origins.shape[1]) == 13,
          f"13 terrain columns ({int(env.scene.terrain.terrain_origins.shape[1])} built)")

    # reference gait
    N = env.num_envs
    v0 = torch.zeros(N, device=env.device)
    q_ref, qd_ref = twist.gait_reference(v0)
    q, _ = twist.leg_state()
    q_def = torch.stack([env.scene["robot"].data.default_joint_pos[:, twist._legs()[k]] for k in ("hip", "thigh", "calf")], -1)
    check(torch.allclose(q_ref, q_def, atol=2e-3) and float(qd_ref.abs().max()) < 1e-3,
          "reference at zero stride == nominal pose, zero velocity")
    ph = torch.rand(N, device=env.device) * 2 * math.pi
    v = torch.full((N,), 5.5, device=env.device)
    f = twist.gait_freq(v)
    a = twist._reference_at(ph, v, f)
    b = twist._reference_at(ph + math.pi, v, f)
    swap = torch.tensor([1, 0, 3, 2], device=env.device)
    a_m = a[:, swap].clone()
    a_m[..., 0] = -a_m[..., 0]                      # hip (about x) flips sign under the mirror
    check(torch.allclose(a_m, b, atol=1e-4), "mirror(trot reference at phi) == reference at phi + pi")
    L = twist.stride(v, f)
    check(float(L.max()) <= 0.40 + 1e-6 and float(L.min()) > 0.2, f"stride at 5.5 m/s: {float(L.mean()):.2f} m at {float(f.mean()):.1f} Hz")
    lim_lo = torch.tensor([-0.754, -1.502, -2.703], device=env.device)     # soft limits (0.9)
    lim_hi = torch.tensor([0.754, 2.361, -0.957], device=env.device)
    v7 = torch.full((N,), 7.0, device=env.device)
    a7 = twist._reference_at(ph, v7, twist.gait_freq(v7))
    check(bool(((a >= lim_lo) & (a <= lim_hi)).all()) and bool(((a7 >= lim_lo) & (a7 <= lim_hi)).all()),
          "reference inside the soft joint limits at 5.5 and 7 m/s")
    del mirror_actions

    print("2. terrain-local cap")
    for _ in range(3):
        obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    check(twist.cap_grid is not None, "speed grid built")
    grid0 = twist.cap_grid.clone()
    print("     seeded caps (easy..hard):")
    for c, nm in enumerate(names):
        print(f"       {nm:22s} " + " ".join(f"{x:4.2f}" for x in grid0[c].tolist()))
    check(float(grid0.min()) >= 0.3 and float(grid0[names.index('flat'), 0]) > 3.0, "grid seeded above the floor")
    cell_spawn = twist._cell_index()
    cell_now = twist.local_cell()
    check(bool((cell_now == cell_spawn).all()), "robot on its spawn tile -> spawn cell")
    tgt = twist.target_command
    check(bool((tgt[:, 0] <= twist.vel_command_b[:, 0] + 1e-6).all()), "target <= command")
    # lower every cell: the target must follow the local cap
    low = torch.full_like(grid0, 0.6)
    twist.set_cap_grid(low)
    twist._target_dirty = True
    tgt = twist.target_command
    fwd = twist.vel_command_b[:, 0] > 0.6
    check(bool(fwd.any()) and bool((tgt[fwd, 0] - 0.6).abs().max() < 1e-5), "lowered caps -> target = local cap")
    twist.set_cap_grid(grid0)
    # off the grid: border -> flat cap
    robot = env.scene["robot"]
    far = robot.data.root_link_pos_w[:, :2] + 5000.0
    c_far = twist.local_cell(far)
    caps_far = twist.local_caps_x(far)
    # a robot moved one tile along the difficulty axis lands in the neighbouring row of its column
    g = twist._tiles
    shift = torch.zeros(N, 2, device=env.device)
    shift[:, g["row_axis"]] = 2.0 * g["half_r"]
    c_next = twist.local_cell(robot.data.root_link_pos_w[:, :2] + shift)
    lv = env.scene.terrain.terrain_levels.long()
    bins = int(grid0.shape[1])
    per_bin = -(-g["rows"] // bins)
    inside = lv + 1 < g["rows"]
    want = env.scene.terrain.terrain_types.long() * bins + ((lv + 1) // per_bin).clamp(max=bins - 1)
    back = twist.local_cell(robot.data.root_link_pos_w[:, :2] - shift)
    want_b = env.scene.terrain.terrain_types.long() * bins + ((lv - 1).clamp(min=0) // per_bin).clamp(max=bins - 1)
    ok_fwd = bool((c_next[inside] == want[inside]).all())
    ok_back = bool((back[lv > 0] == want_b[lv > 0]).all())
    check(ok_fwd or ok_back, "one tile along the difficulty axis -> neighbouring row, same column")
    check(bool((c_far == -1).all()) and bool((caps_far - grid0[names.index('flat'), 0]).abs().max() < 1e-5),
          "off the grid -> border -> flat cap")
    twist._target_dirty = True

    print("3. straight lane")
    twist.cfg.ranges.lin_vel_x = (-1.0, 4.0)
    twist._resample(torch.arange(N, device=env.device))
    s = twist.is_straight_env
    check(bool(s.any()) and bool((twist.vel_command_b[s, 1:].abs().max() < 1e-9))
          and not bool(twist.is_heading_env[s].any()), f"straight envs: (vx, 0, 0), no heading controller ({int(s.sum())})")
    for _ in range(5):
        obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    s2 = twist.is_straight_env
    check(bool((twist.vel_command_b[s2, 2].abs().max() < 1e-9)) if bool(s2.any()) else True,
          "yaw command stays 0 on the straight lane")

    print("4. exam bookkeeping")
    # overspeed: pretend every robot runs 2 m/s faster than a forward at-cap command
    cmd = torch.tensor([4.0, 4.0, 4.0, -1.0])
    tgt = torch.tensor([2.0, 2.0, 4.0, -1.0])
    vel = torch.tensor([4.0, 1.0, 3.5, -0.4])
    e = type(twist).exam_error(cmd, tgt, vel)
    check(torch.allclose(e, torch.tensor([0.0, 1.0, 0.5, 0.6])), f"exam error = shortfall vs target {e.tolist()}")
    # live: standing robots under an at-cap forward command are 100 % short of the target
    twist.time_since_resample[:] = 100.0
    twist.vel_command_b[:, 0] = twist.env_caps_x()
    twist.vel_command_b[:, 1:] = 0.0
    twist.is_probe_env[:] = False
    twist._target_dirty = True
    for k in ("band_x_err", "band_x_mag", "band_x_cnt"):
        twist.metrics[k][:] = 0.0
    twist._update_metrics()
    cnt = twist.metrics["band_x_cnt"]
    vx = robot.data.root_link_lin_vel_b[:, 0]
    want_e = (twist.target_command[:, 0] - vx).clamp(min=0.0)
    check(float(cnt.min()) >= 1.0 and torch.allclose(twist.metrics["band_x_err"], want_e, atol=1e-4)
          and torch.allclose(twist.metrics["band_x_mag"], twist.target_command[:, 0].abs(), atol=1e-4),
          "live band error and magnitude are measured against the target")
    obs, _ = env.reset()

    print("5. rewards and schedule")
    for name in ("gait_imitation", "gait_clock_contact", "straight_line_hold", "straight_yaw_rate", "cot_excess"):
        t = env.reward_manager.get_term_cfg(name)
        r = t.func(env, **t.params)
        lo, hi = (0.0, 1.0 + 1e-6) if t.weight > 0 else (0.0, 1e3)
        check(bool(torch.isfinite(r).all()) and float(r.min()) >= lo and float(r.max()) <= hi,
              f"{name} finite in range (mean {float(r.mean()):.3f}, weight {t.weight})")
    check("bound_gait_clock" not in env.reward_manager.active_terms, "Phase7b bound prior removed")
    sched = {"gait_imitation": (3.0, 0.75)}
    ids = torch.zeros(0, dtype=torch.long, device=env.device)
    keep = env.common_step_counter
    w_seen = []
    for it in (0, 1000, 1750, 2500, 9000):
        env.common_step_counter = it * 24
        w_seen.append(float(p8.imitation_relaxation(env, ids, sched, 1000, 1500, 24)["w/gait_imitation"]))
    env.common_step_counter = keep
    env.reward_manager.get_term_cfg("gait_imitation").weight = 3.0
    check(w_seen == [3.0, 3.0, 1.875, 0.75, 0.75], f"imitation weight schedule {w_seen}")

    print("6. export")
    rcfg = dhav1w_phase8_runner_cfg()
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = PhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    check(tuple(model.gait_freq) == tuple(twist.cfg.gait_freq), f"model clock constants {model.gait_freq}")
    with torch.no_grad():
        model.mlp[0].weight[:, -2:].normal_(0.0, 0.5)
    jit = torch.jit.script(model.as_jit().to(env.device))
    twist.cfg.ranges.lin_vel_x = (-1.0, 5.0)
    twist._resample(torch.arange(N, device=env.device))
    obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    jit.phase.copy_(twist.gait_phase[0:1])
    parity_ok, phase_ok, worst = True, True, 0.0
    dt = float(env.step_dt)
    for _ in range(args.steps):
        td = TensorDict({kk: vv for kk, vv in obs.items()}, batch_size=[N])
        with torch.no_grad():
            act = model(td)
            act_jit = jit(td["actor"][0:1])
        worst = max(worst, float((act[0] - act_jit[0]).abs().max()))
        parity_ok &= bool(torch.allclose(act[0], act_jit[0], atol=1e-4))
        ph_before = twist.gait_phase.clone()
        vx_obs = twist.command[:, 0].clone()
        obs, _, term, trunc, _ = env.step(act)
        done = term | trunc
        expect = torch.remainder(ph_before + 2 * math.pi * twist.gait_freq(vx_obs) * dt, 2 * math.pi)
        phase_ok &= bool(torch.allclose(twist.gait_phase[~done], expect[~done], atol=1e-4))
        if bool(done[0]):
            jit.reset()
    check(phase_ok, "clock advances with the Phase8 frequency law")
    check(parity_ok, f"TorchScript (own clock) == model (env clock), {args.steps} steps, max |da| {worst:.2e}")
    g = obs["gait_phase"]
    check(torch.allclose(g, torch.stack((twist.gait_phase.sin(), twist.gait_phase.cos()), -1), atol=1e-5),
          "gait_phase obs == [sin, cos]")
    del TARGET

    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
