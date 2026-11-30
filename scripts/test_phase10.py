"""Phase10 checks on a live env (CPU is fine).

    python scripts/test_phase10.py
    python scripts/test_phase10.py --ckpt ~/Desktop/p8_run/model_4400.pt --export /tmp/model_4400_mirror_jit.pt

1. exam: 1 % / 2.5 % fall bars
2. mirror actor: without maps == Phase8 actor; with maps mu(M s) == M_a mu(s); estimator loss finite
3. exported TorchScript (own clock + mirror) == model
4. new rewards finite and in range; relaxed imitation weights; flat share
5. a fall is charged to the tile it happened on; actual-speed log
"""

from __future__ import annotations

import argparse
import dataclasses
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
    ap.add_argument("--num_envs", type=int, default=52)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--ckpt", default=None, help="Phase8/10 checkpoint to load into the actor")
    ap.add_argument("--export", default=None, help="write the mirrored TorchScript of --ckpt here")
    args = ap.parse_args()

    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl.phase7b_model import PhaseAdaptiveModel
    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase10_env_cfg import (
        FLAT_SHARE_10, SHARE_10, dhav1w_phase10_env_cfg, exam10)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase10_rl_cfg import dhav1w_phase10_runner_cfg
    from xterra_loco.mjlab.tasks.velocity.mdp import phase10 as p10
    from xterra_loco.mjlab.tasks.velocity.mdp.phase6_curriculums import exam_decision

    print("1. exam")
    ex = exam10()
    got = [exam_decision(4.5, 0.10, 0.30, ff, **ex) for ff in (0.005, 0.02, 0.03, 0.09)]
    check(got == [(1, False), (0, False), (-1, False), (-1, True)], f"falls 0.5/2/3/9 % -> raise/hold/lower/lower now {got}")
    check(exam_decision(5.4, 0.17, 0.90, 0.0, **ex)[0] == 0 and exam_decision(5.4, 0.25, 1.4, 0.0, **ex)[0] == -1,
          "cap 5.4: 0.9 m/s short holds, 1.4 m/s short lowers")
    check(abs(sum(SHARE_10.values()) - 1.0) < 1e-6 and abs(SHARE_10["flat"] - FLAT_SHARE_10) < 1e-9,
          f"spawn shares sum to 1, flat {SHARE_10['flat']:.2f}")

    cfg = dhav1w_phase10_env_cfg(stage=7)
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N = env.num_envs
    n_act = env.action_manager.total_action_dim
    twist = env.command_manager.get_term("twist")
    check(isinstance(twist, p10.Phase10VelocityCommand), "Phase10 command term")

    print("2. mirror actor")
    rcfg = dhav1w_phase10_runner_cfg()
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    import copy
    base_cfg = {k: v for k, v in copy.deepcopy(acfg).items() if k != "mirror"}
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    base = PhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **base_cfg).to(env.device)
    if args.ckpt:
        sd = torch.load(os.path.expanduser(args.ckpt), map_location=env.device, weights_only=False)["actor_state_dict"]
        model.load_state_dict(sd)
        base.load_state_dict(sd)
        print(f"     loaded {args.ckpt}")
    else:
        with torch.no_grad():
            model.mlp[0].weight[:, -2:].normal_(0.0, 0.5)
            model.set_ff_alpha(1.0)
        base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("mirror_")})
    model.eval(), base.eval()
    for _ in range(5):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.3)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    with torch.no_grad():
        a0, b0 = model(td), base(td)
    check(torch.allclose(a0, b0, atol=1e-6), "no maps installed -> identical to the Phase8 actor")
    maps = mirror_maps_from_env(env, model._mirror_groups)
    model.set_mirror_maps(maps)
    from xterra_loco.mjlab.rl.symmetry import mirror_actions, mirror_obs
    td_m = mirror_obs(env, td)
    for g in model._mirror_groups:
        check(torch.allclose(model._mirror_group(g, td[g]), td_m[g], atol=1e-6), f"map of group {g!r} == env mirror")
    with torch.no_grad():
        a, a_m = model(td), model(td_m)
    err = float((a_m - mirror_actions(a)).abs().max())
    bias = float((base(td_m) - mirror_actions(b0)).abs().max())
    check(err < 1e-4, f"mu(M s) == M_a mu(s): max error {err:.1e} (plain actor: {bias:.3f})")
    print(f"     mirrored vs plain mean action: max |da| {float((a - b0).abs().max()):.3f}")
    loss = model.estimator_loss(td)
    check(bool(torch.isfinite(loss)), f"estimator loss on both branches finite ({float(loss):.4f})")

    print("3. export")
    jit = torch.jit.script(model.as_jit().to(env.device))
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
    check(worst < 1e-4, f"TorchScript (clock + mirror) == model, {args.steps} steps, max |da| {worst:.2e}")
    if args.export:
        out = torch.jit.script(model.as_jit().cpu())
        out.reset()
        out.save(os.path.expanduser(args.export))
        print(f"     wrote {args.export}")

    print("4. rewards")
    for name in ("stance_retraction", "wheel_brake", "wheel_air_time", "wheel_overspeed", "flat_sprint"):
        t = env.reward_manager.get_term_cfg(name)
        r = t.func(env, **t.params)
        check(bool(torch.isfinite(r).all()) and float(r.min()) >= 0.0,
              f"{name} finite, >= 0 (mean {float(r.mean()):.3f}, max {float(r.max()):.3f}, weight {t.weight})")
    W = {n: env.reward_manager.get_term_cfg(n).weight for n in ("gait_imitation", "gait_clock_contact", "cot_excess")}
    check(W == {"gait_imitation": 0.75, "gait_clock_contact": 0.5, "cot_excess": -0.4}, f"relaxed weights from step 0 {W}")
    check(env.reward_manager.get_term_cfg("action_rate").params.get("relax") == 0.8, "action_rate fades 0.8 at speed")

    print("5. exam bookkeeping and speed log")
    check(twist.cap_grid is not None, "speed grid built")
    fc = twist.flat_cells()
    names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
    check(fc is not None and fc[0] == names.index("flat") * int(twist.cap_grid.shape[1]), f"flat cells {fc}")
    speed = env.cfg.curriculum["speed_levels"]
    check(speed.func is p10.speed_grid10 and speed.params["min_episodes"] == 120
          and speed.params["exam_kwargs"]["hi_fall_down"] == 0.025, "strict exam wired into speed_levels")
    # robot 0 "falls" one tile away along the difficulty axis: charged there, not to its spawn cell
    g = twist._tiles
    robot = env.scene["robot"]
    lv = env.scene.terrain.terrain_levels.long()
    i = int(torch.argmin(lv)) if int(lv.min()) + 8 < g["rows"] else int(torch.argmax(lv))
    sign = 1.0 if int(lv[i]) + 8 < g["rows"] else -1.0
    pos = robot.data.root_link_pos_w.clone()
    shifted = pos.clone()
    shifted[i, g["row_axis"]] += sign * 16.0 * g["half_r"]          # 8 tiles = 2 difficulty bands
    want = int(twist.local_cell(shifted[:, :2])[i])
    spawn = int(twist._cell_index()[i])
    real_cell = twist.local_cell
    twist.local_cell = lambda pos_xy=None: real_cell(shifted[:, :2] if pos_xy is None else pos_xy)
    env.termination_manager.terminated[:] = False
    env.termination_manager.terminated[i] = True
    twist.episode_cell[i] = spawn
    keep = env.common_step_counter
    env.common_step_counter = max(keep, 1)
    speed.func(env, torch.tensor([i], device=env.device), **speed.params)
    env.common_step_counter = keep
    check(want != spawn and int(twist.episode_cell[i]) == want, f"fall charged to the tile under the robot (cell {spawn} -> {want})")
    # a robot that only timed out is pooled where it ended too (same basis as the falls),
    # and one that ended off the grid is not examined
    env.termination_manager.terminated[:] = False
    twist.episode_cell[i] = spawn
    far = pos.clone()
    far[:, :2] += 1.0e4
    j = (i + 1) % N
    twist.local_cell = lambda pos_xy=None: real_cell(torch.where(
        (torch.arange(N, device=env.device) == j).unsqueeze(1), far[:, :2], shifted[:, :2]) if pos_xy is None else pos_xy)
    env.common_step_counter = max(keep, 1)
    speed.func(env, torch.tensor([i, j], device=env.device), **speed.params)
    env.common_step_counter = keep
    check(int(twist.episode_cell[i]) == want and int(twist.episode_cell[j]) == -1,
          "time-out pooled on its end tile; off-grid end not examined")
    twist.local_cell = real_cell
    env.termination_manager.terminated[:] = False

    log = env.cfg.curriculum["actual_speed"]
    twist._spd = torch.zeros(int(twist.cap_grid.numel()), 2, device=env.device)
    twist._spd[fc[0]] = torch.tensor([4.4 * 500, 500.0])
    twist._spd[fc[0] + fc[1] - 1] = torch.tensor([3.0 * 300, 300.0])
    twist._dash[:] = torch.tensor([4.6 * 400, 400.0])
    env._p10_actual = None
    env.common_step_counter += 1000
    out = log.func(env, torch.zeros(0, dtype=torch.long, device=env.device), **log.params)
    check(abs(float(out["flat/easy"]) - 4.4) < 1e-4 and abs(float(out["flat/hard"]) - 3.0) < 1e-4
          and abs(float(out["flat_dash"]) - 4.6) < 1e-4 and abs(float(out["flat/all"]) - 3.875) < 1e-4,
          f"actual-speed log {{k: round(float(v), 2) for k, v in out.items()}}".replace("{{", "{").replace("}}", "}"))
    print("     ", {k: round(float(v), 2) for k, v in out.items()})

    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
