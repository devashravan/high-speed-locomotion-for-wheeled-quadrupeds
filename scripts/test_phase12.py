"""Phase12 checks on a live env (CPU is fine; on a GPU TF32 is switched off for the export check).

    python scripts/test_phase12.py
    python scripts/test_phase12.py --device cuda:0 --num_envs 256

1. config: full difficulty range, curricula order, strict terminations, rewards, clock to 6 Hz,
   speed seed / ceilings, deploy.yaml forward range, PPO from scratch
2. learning-progress shares and the row unlock rule
3. spawn: easy rows at the start, rows follow the unlock, types follow the shares
4. resume-safe iteration clock; imitation / penalty / CaT schedules
5. strictness: self-collision is a failure (not a time-out) and terminates after its start
   iteration; CaT includes self-collision and leg contact
6. rewards and observations finite under random actions
7. warm start refused
8. fresh mirror actor: TorchScript (own 6 Hz clock + mirror) == model
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from pathlib import Path
from types import SimpleNamespace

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
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.deploy.mjlab_writer import _trained_lin_vel_x
    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase12_env_cfg import (
        IMITATION_12, PENALTY_STAGES_12, SHARE_12, X_MAX_12, dhav1w_phase12_env_cfg)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase12_rl_cfg import (
        Phase12Runner, dhav1w_phase12_runner_cfg)
    from xterra_loco.mjlab.tasks.velocity.mdp import phase12 as p12

    # ------------------------------------------------------------------ 1
    print("1. config")
    cfg = dhav1w_phase12_env_cfg(stage=7)
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    check(tuple(gen.difficulty_range) == (0.0, 1.0) and gen.num_rows == 10,
          f"10 rows over difficulty {gen.difficulty_range}")
    check(abs(sum(SHARE_12.values()) - 1.0) < 1e-6 and set(SHARE_12) == set(names), "base shares sum to 1")
    check(list(cfg.curriculum)[:3] == ["stages", "terrain_sampler", "speed_levels"],
          f"curricula {list(cfg.curriculum)}")
    check("self_collision" in cfg.terminations and not cfg.terminations["self_collision"].time_out,
          f"terminations {list(cfg.terminations)} (self-collision is a failure)")
    R = cfg.rewards
    check(R["cat_constraints"].func is p12.cat12 and R["termination_penalty"].weight < 0
          and R["leg_torque_reserve"].weight < 0 and R["self_collision"].weight <= -5.0,
          "CaT12, termination penalty, torque reserve, self-collision x5")
    check(R["gait_imitation"].weight == IMITATION_12["gait_imitation"][0], "imitation starts strong (3.0)")
    tw = cfg.commands["twist"]
    check(tuple(tw.gait_freq) == (1.6, 0.4, 2.0, 6.0) and tw.stick_max == 10.0, f"clock {tw.gait_freq}, stick 10")
    sp = cfg.curriculum["speed_levels"].params
    check(sp["seed_by_terrain"]["*"] == 1.0 and sp["x_max_by_terrain"] == X_MAX_12
          and sp["exam_kwargs"]["fall_up"] == 0.015, "seed 1.0 m/s, ceilings, raise below 1.5 % per run")
    lo, hi = _trained_lin_vel_x(cfg, tw.ranges.lin_vel_x)
    check(hi == max(X_MAX_12.values()), f"deploy.yaml lin_vel_x [{lo}, {hi}]")
    rcfg = dhav1w_phase12_runner_cfg()
    check(tuple(rcfg.actor.gait_freq) == tuple(tw.gait_freq), "exported clock == training clock")
    check(rcfg.algorithm.learning_rate == 1e-3 and rcfg.algorithm.entropy_coef == 0.005
          and rcfg.experiment_name.endswith("phase12"), "PPO lr 1e-3, entropy 0.005")
    play = dhav1w_phase12_env_cfg(play=True, stage=7)
    check("self_collision" not in play.terminations and not play.curriculum, "play cfg: no curricula")

    # ------------------------------------------------------------------ 2
    print("2. learning progress and unlock rule")
    s = p12.lp_shares([0.5, 0.25, 0.25], [0.0, 0.0, 0.2], mix=0.5)
    check(abs(sum(s) - 1) < 1e-9 and s[2] > 0.25 and s[0] >= 0.25, f"progressing type gets more {[round(x, 3) for x in s]}")
    s0 = p12.lp_shares([0.5, 0.25, 0.25], [0.0, 0.0, 0.0], mix=0.5)
    check(max(abs(a - b) for a, b in zip(s0, [0.5, 0.25, 0.25])) < 1e-3, "no progress -> base shares")
    got = [p12.unlock_decision(f, 5000, min_episodes=3000, up=0.08, down=0.2) for f in (0.05, 0.1, 0.3)]
    check(got == [1, 0, -1] and p12.unlock_decision(0.0, 100, min_episodes=3000, up=0.08, down=0.2) == 0,
          f"fail 5/10/30 % -> open/hold/close {got}; too few episodes -> hold")

    # ------------------------------------------------------------------ 3
    print("3. spawn")
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N = env.num_envs
    n_act = env.action_manager.total_action_dim
    terr = env.scene.terrain
    check(int(terr.terrain_levels.max()) <= 2, f"start rows 0-{int(terr.terrain_levels.max())}")
    check(env._xt_speed_grid[names.index("flat")] == 1.5 and env._xt_speed_grid[names.index("obstacles")] == 1.0,
          f"limits from the scratch seed {env._xt_speed_grid}")
    ids = torch.arange(N, device=env.device)
    term = env.curriculum_manager.get_term_cfg("terrain_sampler")
    env._xt_speed12_rows = 9
    p12.terrain_sampler12(env, ids, **term.params)
    check(int(terr.terrain_levels.max()) > 2 and int(terr.terrain_levels.max()) <= 9,
          f"rows 0-9 open -> levels up to {int(terr.terrain_levels.max())}")
    o = terr.terrain_origins[terr.terrain_levels.long(), terr.terrain_types.long()]
    check(bool(torch.allclose(o, terr.env_origins)), "env origins follow (row, type)")
    st = env._p12_terrain
    st["shares_t"] = torch.zeros(len(names), device=env.device)
    st["shares_t"][names.index("flat")] = 1.0
    st["lp_it"] = p12.p12_iter(env)            # no LP refresh in this call
    p12.terrain_sampler12(env, ids, **term.params)
    check(bool((terr.terrain_types == names.index("flat")).all()), "types drawn from the shares")
    st["shares"] = None
    env._xt_speed12_rows = 2
    p12.terrain_sampler12(env, ids, **term.params)

    # ------------------------------------------------------------------ 4
    print("4. schedules")
    stg = env.curriculum_manager.get_term_cfg("stages")
    rm = env.reward_manager
    env._p12_iter_override = 5000.0
    out = p12.stages12(env, ids, **stg.params)
    check(abs(float(out["iteration"]) - 5000) < 1e-6, f"iteration clock ({float(out['iteration'])})")
    check(abs(rm.get_term_cfg("gait_imitation").weight - 0.75 * 1.0) < 1e-6 or
          abs(rm.get_term_cfg("gait_imitation").weight - (3.0 + 0.75 * (0.75 - 3.0))) < 1e-6,
          f"imitation at 5000: {rm.get_term_cfg('gait_imitation').weight:.3f}")
    a = float(out["penalty_stage"])
    want = PENALTY_STAGES_12["cot_excess"]["weight"]
    check(abs(a - 2000 / 3000) < 1e-6 and abs(rm.get_term_cfg("cot_excess").weight - (want[0] + a * (want[1] - want[0]))) < 1e-6,
          f"penalty stage {a:.3f} at 5000")
    check(float(out["cat_scale"]) == 1.0, "CaT at full strength after 1000 iterations")
    env._p12_iter_override = 0.0
    out = p12.stages12(env, ids, **stg.params)
    check(rm.get_term_cfg("gait_imitation").weight == 3.0 and float(out["cat_scale"]) == 0.0, "iteration 0: imitation 3.0, CaT off")
    env._p12_iter_override = 400.0
    p12.stages12(env, ids, **stg.params)
    env._p12_iter_override = None

    # ------------------------------------------------------------------ 5
    print("5. strictness")
    tm = env.termination_manager
    sc_cfg = tm.get_term_cfg("self_collision")
    fake = SimpleNamespace(num_envs=2, device=env.device, common_step_counter=0, _p12_iter_override=1000.0,
                           scene={"self_contact": SimpleNamespace(data=SimpleNamespace(
                               found=torch.tensor([[0, 0, 1, 0], [0, 0, 0, 0]], device=env.device),
                               force=torch.tensor([[[0, 0, 0]] * 2 + [[0, 9.0, 0]] + [[0, 0, 0]],
                                                   [[0, 0, 0]] * 4], dtype=torch.float32, device=env.device)))})
    hit = p12.self_collision_term(fake, **sc_cfg.params)
    check(hit.tolist() == [True, False], f"self-collision (9 N) terminates after iteration {sc_cfg.params['start_iter']}")
    fake._p12_iter_override = 0.0
    check(not bool(p12.self_collision_term(fake, **sc_cfg.params).any()), "not before the start iteration")
    fake.scene["self_contact"].data.force[0, 2, 1] = 2.0
    fake._p12_iter_override = 1000.0
    check(not bool(p12.self_collision_term(fake, **sc_cfg.params).any()), "2 N graze does not terminate")
    check("self_collision" in tm.active_terms, "self-collision termination active")

    # ------------------------------------------------------------------ 6
    print("6. rewards")
    for _ in range(25):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.5)
    bad = []
    for name in rm.active_terms:
        t = rm.get_term_cfg(name)
        if not bool(torch.isfinite(t.func(env, **t.params)).all()):
            bad.append(name)
    check(not bad, f"all {len(rm.active_terms)} rewards finite {bad}")
    cat = rm.get_term_cfg("cat_constraints")
    d = cat.func(env, **cat.params)
    check(bool((d >= 0).all()) and float(d.max()) <= cat.params["cat_max"] + 1e-6
          and env._xt_cat_delta is not None, f"CaT delta in [0, {cat.params['cat_max']}] (mean {float(d.mean()):.3f})")
    r = rm.get_term_cfg("leg_torque_reserve")
    v = r.func(env, **r.params)
    check(bool(torch.isfinite(v).all()) and float(v.min()) >= 0, f"torque reserve >= 0 (mean {float(v.mean()):.3f})")
    check(all(bool(torch.isfinite(x).all()) for x in obs.values()), "observations finite")

    # ------------------------------------------------------------------ 7
    print("7. warm start refused")
    os.environ["XTERRA_WARM_START"] = "/tmp/x.pt"
    try:
        Phase12Runner(None, {}, None, "cpu")
        check(False, "warm start refused")
    except SystemExit as e:
        check("from scratch" in str(e), "warm start refused")
    finally:
        os.environ.pop("XTERRA_WARM_START", None)

    # ------------------------------------------------------------------ 8
    print("8. fresh mirror actor and export")
    twist = env.command_manager.get_term("twist")
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    model.set_mirror_maps(mirror_maps_from_env(env, model._mirror_groups))
    model.eval()
    jit = torch.jit.script(model.as_jit().to(env.device))
    check(abs(jit.f_max - 6.0) < 1e-9, f"exported clock f_max {jit.f_max} Hz")
    jit.phase.copy_(twist.gait_phase[0:1])
    worst = 0.0
    for _ in range(args.steps):
        td = TensorDict({kk: vv for kk, vv in obs.items()}, batch_size=[N])
        with torch.no_grad():
            act = model(td)
            act_jit = jit(td["actor"][0:1])
        worst = max(worst, float((act[0] - act_jit[0]).abs().max()))
        obs, _, tt, tr, _ = env.step(act)
        if bool((tt | tr)[0]):
            jit.reset()
            jit.phase.copy_(twist.gait_phase[0:1])
    check(worst < 1e-4, f"TorchScript (clock + mirror) == model over {args.steps} steps, max |da| {worst:.2e}")

    print()
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)}): " + "; ".join(FAIL))
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
