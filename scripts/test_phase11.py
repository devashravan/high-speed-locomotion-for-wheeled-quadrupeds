"""Phase11 checks on a live env (CPU is fine).

    python scripts/test_phase11.py
    python scripts/test_phase11.py --ckpt runs/p8_4400_mirror/model_4400_mirror.pt

1. config: one medium difficulty, spawn shares, ceilings, curricula, clock to 5.2 Hz,
   deploy.yaml forward range, exploration settings
2. exam on fall probability per run; medium-difficulty seed from a 4-bin grid
3. one limit per terrain; the cell under a robot on its spawn tile is its terrain type
4. running start: robot moving at v0 along its heading, wheels at v0 / R, reward
   reference starting at v0, gait clock not at 0
5. commands near the current speed
6. falls charged only when running fast; exam raises / lowers a terrain's limit
7. penalty stages: half strength first, Phase10 values after the ramp
8. rewards finite; trot imitation faded out above 7 m/s
9. mirror actor from the warm-start checkpoint, TorchScript (own 5.2 Hz clock) == model
10. per-dimension std cap (legs 0.8, wheels 0.4)
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
from pathlib import Path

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
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--ckpt", default=None, help="Phase8/10/11 checkpoint to load into the actor")
    args = ap.parse_args()

    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.deploy.mjlab_writer import _trained_lin_vel_x
    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase11_env_cfg import (
        PENALTY_STAGES_11, SHARE_11, X_MAX_11, dhav1w_phase11_env_cfg)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase11_rl_cfg import (
        Phase11Runner, dhav1w_phase11_runner_cfg)
    from xterra_loco.mjlab.tasks.velocity.mdp import phase11 as p11

    # ------------------------------------------------------------------ 1
    print("1. config")
    cfg = dhav1w_phase11_env_cfg(stage=7)
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    check(tuple(gen.difficulty_range) == (0.4, 0.6) and gen.num_rows == 10 and gen.curriculum,
          f"rows 10 at difficulty {gen.difficulty_range} (one column per terrain type)")
    obst = gen.sub_terrains["obstacles"].obstacle_height_range
    h = [obst[0] + d * (obst[1] - obst[0]) for d in gen.difficulty_range]
    check(0.08 <= h[0] and h[1] <= 0.12, f"obstacles {h[0] * 100:.0f}-{h[1] * 100:.0f} cm")
    check(abs(sum(SHARE_11.values()) - 1.0) < 1e-6 and set(SHARE_11) == set(names),
          f"spawn shares sum to 1 over the 13 types (flat {SHARE_11['flat']}, rough {SHARE_11['random_rough']})")
    cur = set(cfg.curriculum)
    check(cur == {"speed_levels", "penalty_stages"}, f"curricula {sorted(cur)}")
    check(cfg.episode_length_s == 20.0 and "running_start" in cfg.events, "20 s episodes, running_start event")
    tw = cfg.commands["twist"]
    check(tuple(tw.gait_freq) == (1.6, 0.4, 2.0, 5.2) and tw.stick_max == 9.0 and tw.fullstick_exclude == (),
          f"clock {tw.gait_freq}, stick to {tw.stick_max} m/s on every terrain")
    rcfg = dhav1w_phase11_runner_cfg()
    check(tuple(rcfg.actor.gait_freq) == tuple(tw.gait_freq), "exported clock == training clock")
    check(rcfg.algorithm.entropy_coef == 0.004 and rcfg.algorithm.learning_rate == 1e-4
          and rcfg.actor.distribution_cfg["std_range"][1] == 0.8,
          f"entropy {rcfg.algorithm.entropy_coef}, LR {rcfg.algorithm.learning_rate}, std cap 0.8")
    lo, hi = _trained_lin_vel_x(cfg, (-0.5, 0.5))
    check(hi == max(X_MAX_11.values()), f"deploy.yaml lin_vel_x [{lo}, {hi}]")
    check("flat_sprint" not in cfg.rewards and {"easy_sprint", "swing_protraction"} <= set(cfg.rewards)
          and cfg.rewards["gait_imitation"].func is p11.fade_above, "reward set (easy_sprint, swing_protraction, faded imitation)")

    # ------------------------------------------------------------------ 2
    print("2. exam")
    got = [p11.exam11(5.0, pf, 0.05, 0.2)[0] for pf in (0.01, 0.03, 0.07)] + [p11.exam11(5.0, 0.2, 0.05, 0.2)]
    check(got == [1, 0, -1, (-1, True)], f"fall 1/3/7/20 % per run -> raise/hold/lower/lower now {got}")
    check(p11.exam11(7.0, 0.0, 0.10, 0.70)[0] == 1 and p11.exam11(7.0, 0.0, 0.20, 1.2)[0] == 0
          and p11.exam11(7.0, 0.0, 0.40, 2.8)[0] == -1, "cap 7: 0.7 m/s short raises, 1.2 holds, 2.8 lowers")
    p8 = [5.4, 5.1, 4.8, 3.93] + [5.49, 5.49, 5.34, 4.48] + [0.0] * 44
    caps, src = p11.seed_caps11(names, p8, p11.SEED_11, 0.8, X_MAX_11)
    check(src.startswith("4-bin") and caps[0] == 5.4 and abs(caps[1] - 5.415) < 1e-6,
          f"4-bin grid -> medium: flat {caps[0]} (bin 0), rough {caps[1]} (bins 1-2)")
    caps, src = p11.seed_caps11(names, None, p11.SEED_11, 0.8, X_MAX_11)
    check(src == "seed" and caps[names.index("stairs")] == 0.9, "fresh seed from p8_4400's medium limits")

    # ------------------------------------------------------------------ 3
    print("3. per-terrain limits")
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N = env.num_envs
    n_act = env.action_manager.total_action_dim
    twist = env.command_manager.get_term("twist")
    ref = env.command_manager.get_term("twist_ref")
    check(isinstance(twist, p11.Phase11VelocityCommand) and isinstance(ref, p11.RunningStartReference),
          "Phase11 command and running-start reference")
    check(twist.cap_grid is not None and tuple(twist.cap_grid.shape) == (len(names), 1), "13 x 1 limit grid")
    cell = twist.local_cell()
    types = env.scene.terrain.terrain_types.long()
    inside = cell >= 0
    check(bool(inside.any()) and bool((cell[inside] == types[inside]).all()),
          f"cell under the robot == its terrain type ({int(inside.sum())}/{N} on their tile)")
    check(len(set(types.tolist())) == len(names), "every terrain type has robots")

    # ------------------------------------------------------------------ 4
    print("4. running start")
    em = env.event_manager
    rs_cfg = em._mode_term_cfgs["reset"][em._mode_term_names["reset"].index("running_start")]
    rs_cfg.params["prob"] = 1.0
    obs, _ = env.reset()
    rs_cfg.params["prob"] = 0.25
    robot = env.scene["robot"]
    d = robot.data
    qv = d.data.qvel[:, d.indexing.free_joint_v_adr[:3]]
    quat = d.data.qpos[:, d.indexing.free_joint_q_adr[3:7]]
    from mjlab.utils.lab_api.math import quat_apply_inverse
    vb = quat_apply_inverse(quat, qv)
    v0 = twist.running_v0
    cap = twist.env_caps_x()
    moving = v0 > 0
    check(bool(moving.all()) and bool((v0 <= cap + 1e-5).all()) and bool((v0 >= 0.3 * cap - 1e-5).all()),
          f"all robots start moving, v0 in [0.3, 1.0] x limit (mean {float(v0.mean()):.2f} m/s)")
    check(float((vb[:, 0] - v0).abs().max()) < 1e-4 and float(vb[:, 1:].abs().max()) < 1e-4,
          "body velocity = (v0, 0, 0)")
    wj = rs_cfg.params["wheel_cfg"].joint_ids
    wv = robot.data.joint_vel[:, wj]
    check(float((wv - (v0 / 0.086).unsqueeze(1)).abs().max()) < 1e-3, "wheels spin at v0 / R")
    tgt = env.command_manager.get_command("twist_target")[:, 0]
    want = torch.where(tgt > 0, torch.minimum(v0, tgt.clamp(min=0)), torch.zeros_like(v0))
    # the ramp has taken one step since the reset; standing-lane robots (command zeroed on that
    # first update) brake from the running-start speed instead
    gap = torch.where(twist.is_standing_env, torch.zeros_like(want), ref.command[:, 0] - want)
    step = max(ref.cfg.accel, ref.cfg.decel) * env.step_dt + 1e-5
    check(float(gap.abs().max()) <= step,
          f"reward reference starts at min(v0, target) (max gap {float(gap.abs().max()):.3f} after one ramp step)")
    check(float(twist.gait_phase.std()) > 0.5, f"gait clock at random phases (std {float(twist.gait_phase.std()):.2f} rad)")
    for _ in range(3):
        obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    vx = robot.data.root_link_lin_vel_b[:, 0]
    check(float(vx.mean()) > 0.5 * float(v0.mean()), f"still moving after 3 steps (mean vx {float(vx.mean()):.2f})")
    obs, _ = env.reset()
    check(0 < int((twist.running_v0 > 0).sum()) < N, f"default share: {int((twist.running_v0 > 0).sum())}/{N} running starts")

    # ------------------------------------------------------------------ 5
    print("5. near-speed commands")
    for _ in range(10):
        obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    twist.cfg.rel_near_envs = 1.0
    ids = torch.arange(N, device=env.device)
    twist.command_counter[ids] = torch.clamp(twist.command_counter[ids], min=1)
    twist._resample_command(ids)
    twist.cfg.rel_near_envs = 0.25
    near = twist.is_near_env
    v = robot.data.root_link_lin_vel_b[:, 0].clamp(min=0)
    x = twist.vel_command_b[:, 0]
    lc = twist.local_caps_x()
    ok = (x >= torch.minimum((v - 1.0).clamp(min=0.5), lc.clamp(min=0.5)) - 1e-4) & (x <= torch.minimum(v + 1.5, lc.clamp(min=0.5)) + 1e-4)
    check(bool(near.any()) and bool(ok[near].all()), f"{int(near.sum())} segments in [v - 1, v + 1.5] within the tile limit")

    # ------------------------------------------------------------------ 6
    print("6. falls and exam")
    speed = env.cfg.curriculum["speed_levels"]
    flat = names.index("flat")
    cell = twist.local_cell()
    i = int(torch.nonzero(cell >= 0)[0])
    c = int(cell[i])
    twist.win.zero_()
    tm = env.termination_manager
    tm.terminated[:] = False
    tm.terminated[i] = True
    twist.vel_command_b[i, 0] = 9.0
    twist._target_dirty = True
    twist.count_falls(torch.tensor([i], device=env.device))
    hit = float(twist.win[5, c])
    twist.vel_command_b[i, 0] = 0.2
    twist._target_dirty = True
    twist.count_falls(torch.tensor([i], device=env.device))
    check(hit == 1.0 and float(twist.win[5, c]) == 1.0, "fall at the limit charged to the tile under the robot; slow fall not")
    tm.terminated[:] = False
    before = list(env._xt_speed_grid)
    twist.win.zero_()
    w = torch.tensor([5000.0, 3000.0, 0.05 * 3000 * 5.4, 3000 * 5.4, 3000 * 5.2, 1.0])   # 0.3 % per run, 5 % short
    twist.win[:, flat] = w.to(env.device)
    bad = names.index("obstacles")
    twist.win[:, bad] = torch.tensor([5000.0, 3000.0, 0.0, 3000 * 3.5, 3000 * 3.5, 60.0], device=env.device)  # 16 %
    env.common_step_counter += 2000
    env._p11_exam["last"] = -10 ** 9
    out = speed.func(env, torch.zeros(0, dtype=torch.long, device=env.device), **speed.params)
    after = env._xt_speed_grid
    check(abs(after[flat] - (before[flat] + 0.25)) < 1e-6 and abs(after[bad] - (before[bad] - 0.25)) < 1e-6,
          f"flat {before[flat]} -> {after[flat]} (raised), obstacles {before[bad]} -> {after[bad]} (lowered at once)")
    check(abs(float(twist.cap_grid[flat, 0]) - after[flat]) < 1e-6, "new limit pushed to the command")
    check(abs(float(out["p_fall_run/obstacles"]) - (1 - math.exp(-60 / 5000 * 15))) < 1e-6,
          f"p_fall_run/obstacles {float(out['p_fall_run/obstacles']):.3f}; logged {sorted(out)[:4]} ...")

    # ------------------------------------------------------------------ 7
    print("7. penalty stages")
    ps = env.cfg.curriculum["penalty_stages"]
    rm = env.reward_manager
    keep = env.common_step_counter
    env.common_step_counter = 0
    ps.func(env, torch.zeros(0, dtype=torch.long, device=env.device), **ps.params)
    a = {n: (rm.get_term_cfg(n).weight if "weight" in s else rm.get_term_cfg(n).params[next(iter(s))])
         for n, s in PENALTY_STAGES_11.items()}
    env.common_step_counter = 24 * 4000
    ps.func(env, torch.zeros(0, dtype=torch.long, device=env.device), **ps.params)
    b = {n: (rm.get_term_cfg(n).weight if "weight" in s else rm.get_term_cfg(n).params[next(iter(s))])
         for n, s in PENALTY_STAGES_11.items()}
    env.common_step_counter = keep
    want_a = {n: next(iter(s.values()))[0] for n, s in PENALTY_STAGES_11.items()}
    want_b = {n: next(iter(s.values()))[1] for n, s in PENALTY_STAGES_11.items()}
    check(a == want_a, f"stage A {a}")
    check(all(abs(b[n] - want_b[n]) < 1e-12 for n in b), f"after the ramp == Phase10 {b}")

    # ------------------------------------------------------------------ 8
    print("8. rewards")
    for _ in range(20):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.3)
    for name in rm.active_terms:
        t = rm.get_term_cfg(name)
        r = t.func(env, **t.params)
        if not bool(torch.isfinite(r).all()):
            check(False, f"{name} finite")
    for name in ("swing_protraction", "stance_retraction", "easy_sprint"):
        t = rm.get_term_cfg(name)
        r = t.func(env, **t.params)
        check(bool(torch.isfinite(r).all()) and float(r.min()) >= 0.0,
              f"{name} >= 0 (mean {float(r.mean()):.3f}, max {float(r.max()):.3f}, weight {t.weight})")
    check(rm.get_term_cfg("stance_retraction").params["max_rate"] == 4.5, "stance_retraction pays up to 4.5 m/s")
    gi = rm.get_term_cfg("gait_imitation")
    saved = ref._ref.clone()
    ref._ref[:, 0] = 4.5
    r_mid = gi.func(env, **gi.params)
    ref._ref[:, 0] = 7.5
    r_hi = gi.func(env, **gi.params)
    ref._ref.copy_(saved)
    check(float(r_mid.mean()) > 0.0 and float(r_hi.abs().max()) == 0.0,
          f"trot imitation on at 4.5 m/s ({float(r_mid.mean()):.3f}), off at 7.5 m/s")
    check(all(bool(torch.isfinite(v).all()) for v in obs.values()), "observations finite")

    # ------------------------------------------------------------------ 9
    print("9. mirror actor and export")
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    if args.ckpt:
        sd = torch.load(os.path.expanduser(args.ckpt), map_location=env.device, weights_only=False)["actor_state_dict"]
        model.load_state_dict(sd)
        print(f"     loaded {args.ckpt}")
    model.set_mirror_maps(mirror_maps_from_env(env, model._mirror_groups))
    model.eval()
    jit = torch.jit.script(model.as_jit().to(env.device))
    check(abs(jit.f_max - 5.2) < 1e-9, f"exported clock f_max {jit.f_max} Hz")
    jit.phase.copy_(twist.gait_phase[0:1])
    worst = 0.0
    for _ in range(args.steps):
        td = TensorDict({kk: vv for kk, vv in obs.items()}, batch_size=[N])
        with torch.no_grad():
            act = model(td)
            act_jit = jit(td["actor"][0:1])
        worst = max(worst, float((act[0] - act_jit[0]).abs().max()))
        obs, _, term, trunc, _ = env.step(act)
        if bool((term | trunc)[0]):
            jit.reset()
            jit.phase.copy_(twist.gait_phase[0:1])
    check(worst < 1e-4, f"TorchScript (clock + mirror) == model over {args.steps} steps, max |da| {worst:.2e}")

    # ------------------------------------------------------------------ 10
    print("10. exploration")

    class _Fake:
        pass

    fake = _Fake()
    fake.alg = _Fake()
    fake.alg._raw_actor = model
    with torch.no_grad():
        model.distribution.std_param.copy_(torch.tensor([0.33, 0.30, 0.28, 0.88] * 4))
    Phase11Runner._exploration(fake, warm=True)
    model.distribution.update(torch.zeros(2, n_act, device=env.device))
    std = model.distribution.std[0]
    legs = torch.ones(n_act, dtype=torch.bool)
    legs[3::4] = False
    check(torch.allclose(std[legs.to(std.device)], torch.full((12,), 0.45, device=std.device))
          and torch.allclose(std[~legs.to(std.device)], torch.full((4,), 0.4, device=std.device)),
          f"warm-start std: legs raised to 0.45, wheels capped at 0.4 ({[round(float(s), 2) for s in std[:4]]})")
    with torch.no_grad():
        model.distribution.std_param.fill_(2.0)
    model.distribution.update(torch.zeros(2, n_act, device=env.device))
    std = model.distribution.std[0]
    check(abs(float(std[legs.to(std.device)].max()) - 0.8) < 1e-6 and abs(float(std[~legs.to(std.device)].max()) - 0.4) < 1e-6,
          "std caps: legs 0.8, wheels 0.4")

    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
