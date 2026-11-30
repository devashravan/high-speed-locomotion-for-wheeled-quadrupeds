"""Phase13 checks on a live env (CPU is fine; on a GPU TF32 is switched off for the export check).

    python scripts/test_phase13.py
    python scripts/test_phase13.py --device cuda:0 --num_envs 256

1. config: 8 competition terrain types (no slopes / stairs), heights <= 10 cm, shares, all rows
   open, loosened exam, seeds / ceilings, leg-drive and threshold rewards, CaT <= 0.05,
   self-collision termination, PPO lr 1e-4 / entropy 0.002, deploy.yaml forward range
2. wheels as the evaluator: compiled condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001;
   rolling coefficient randomized per robot inside 0.005-0.015
3. noise fix: raw std moved inside its caps, and the entropy gradient reaches it
4. rewards: stroke sign (back-sweep pays, forward drag costs), flight penalty, all finite
5. warm start: p8_4400_mirror loads into the Phase13 actor; TorchScript (clock + mirror) == model
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FAIL: list[str] = []
WARM = ROOT / "runs/p8_4400_mirror/model_4400_mirror.pt"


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

    import mujoco
    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.deploy.mjlab_writer import _trained_lin_vel_x
    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase13_env_cfg import (
        HEIGHTS_13, SHARE_13, X_MAX_13, dhav1w_phase13_env_cfg)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase13_rl_cfg import (
        dhav1w_phase13_runner_cfg, std_inside_caps)
    from xterra_loco.mjlab.tasks.velocity.mdp import phase13 as p13

    # ------------------------------------------------------------------ 1
    print("1. config")
    cfg = dhav1w_phase13_env_cfg(stage=7)
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    check(names == list(SHARE_13) and not {"stairs", "hf_pyramid_slope", "side_slope", "perlin"} & set(names),
          f"terrain types {names}")
    check(abs(sum(SHARE_13.values()) - 1.0) < 1e-9 and SHARE_13["flat"] >= 0.5, "shares sum to 1, flat >= 0.5")
    check(all(getattr(gen.sub_terrains[k], f)[1] <= 0.10 for k, (f, _) in HEIGHTS_13.items()),
          "every type tops out at <= 10 cm")
    check(tuple(gen.difficulty_range) == (0.0, 1.0) and cfg.scene.terrain.max_init_terrain_level == gen.num_rows - 1,
          "difficulty 0-1, all rows open")
    check(list(cfg.curriculum)[:2] == ["terrain_sampler", "speed_levels"], f"curricula {list(cfg.curriculum)}")
    sp = cfg.curriculum["speed_levels"].params
    ek = sp["exam_kwargs"]
    check((ek["fall_up"], ek["fall_down"], ek["fall_hard"]) == (0.10, 0.20, 0.35), f"exam bars {ek['fall_up']}/{ek['fall_down']}/{ek['fall_hard']}")
    check(sp["x_max_by_terrain"] == X_MAX_13 and sp["seed_by_terrain"]["flat"] == 4.25, "ceilings and seeds")
    R = cfg.rewards
    check("stance_retraction" not in R and R["stance_stroke"].weight > 0 and R["easy_sprint"].weight == 2.0,
          "signed stroke replaces retraction, sprint x2")
    check(all(R[k].weight < 0 for k in ("leg_torque_reserve", "leg_speed_reserve", "no_wheel_down",
                                         "joint_pos_limits", "self_collision", "termination_penalty")),
          "threshold penalties negative")
    check(R["cat_constraints"].params["cat_max"] <= 0.05, f"CaT max {R['cat_constraints'].params['cat_max']}")
    check("self_collision" in cfg.terminations and not cfg.terminations["self_collision"].time_out,
          "self-collision terminates (a failure)")
    rcfg = dhav1w_phase13_runner_cfg()
    check(rcfg.algorithm.learning_rate == 1e-4 and rcfg.algorithm.entropy_coef == 0.002
          and rcfg.experiment_name.endswith("phase13"), "PPO lr 1e-4, entropy 0.002")
    tw = cfg.commands["twist"]
    lo, hi = _trained_lin_vel_x(cfg, tw.ranges.lin_vel_x)
    check(hi == max(X_MAX_13.values()), f"deploy.yaml lin_vel_x [{lo}, {hi}]")
    play = dhav1w_phase13_env_cfg(play=True, stage=7)
    check(not play.curriculum and "wheel_rolling" in play.events, "play: no curricula, evaluator wheels")

    # ------------------------------------------------------------------ 2
    print("2. wheels")
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N, n_act = env.num_envs, env.action_manager.total_action_dim
    m = env.sim.mj_model
    wid = [i for i in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").endswith("wheel_collision")]
    check(len(wid) == 4 and all(int(m.geom_condim[i]) == 6 for i in wid), "4 wheels, condim 6")
    check(all(abs(m.geom_friction[i][0] - 0.8) < 1e-6 and abs(m.geom_friction[i][1] - 0.02) < 1e-6
              and abs(m.geom_solimp[i][2] - 0.001) < 1e-9 for i in wid), "friction 0.8 / 0.02, solimp width 0.001")
    roll = env.sim.model.geom_friction[:, wid, 2]
    check(float(roll.min()) >= 0.005 - 1e-6 and float(roll.max()) <= 0.015 + 1e-6 and float(roll.std()) > 0,
          f"rolling {float(roll.min()):.4f}-{float(roll.max()):.4f} m per robot")
    check(bool((roll == roll[:, :1]).all()), "same rolling coefficient on a robot's four wheels")

    # ------------------------------------------------------------------ 3
    print("3. action noise inside its caps")
    raw = torch.tensor([0.33, 0.30, 0.28, 0.88, 0.34, 0.31, 0.28, 0.85] * 2)
    s = std_inside_caps(raw, 0.5, 0.4, 0.30)
    check(bool((s[3::4] <= 0.36 + 1e-6).all()) and bool((s[0::4] >= 0.30).all()) and float(s.max()) <= 0.45 + 1e-6,
          f"p8_4400_mirror-like std -> {[round(float(x), 2) for x in s[:4]]}")
    p = s.clone().requires_grad_(True)
    hi = torch.tensor([0.5, 0.5, 0.5, 0.4] * 4)
    ent = torch.distributions.Normal(torch.zeros(16), p.clamp(torch.full_like(hi, 1e-6), hi)).entropy().sum()
    ent.backward()
    check(bool((p.grad.abs() > 0).all()), "entropy gradient reaches every std (Phase12's was 0)")

    # ------------------------------------------------------------------ 4
    print("4. rewards")
    for _ in range(25):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.5)
    rm = env.reward_manager
    bad = [n for n in rm.active_terms if not bool(torch.isfinite(rm.get_term_cfg(n).func(env, **rm.get_term_cfg(n).params)).all())]
    check(not bad, f"all {len(rm.active_terms)} rewards finite {bad}")
    import xterra_loco.mjlab.tasks.velocity.mdp.phase13 as mod
    saved = (mod._wheel_force, mod._axle_vx_b, mod._gate)
    try:
        fake = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
            root_link_lin_vel_b=torch.tensor([[6.0, 0, 0], [6.0, 0, 0]])))})
        mod._wheel_force = lambda e, s: torch.tensor([[50.0, 50, 0, 0], [50.0, 50, 0, 0]])
        mod._gate = lambda e, c, a, b: torch.ones(2)
        mod._axle_vx_b = lambda e, s: torch.tensor([[4.0, 4.0, 9, 9], [7.0, 7.0, 0, 0]])
        st = p13.stance_stroke13(fake, "s", SimpleNamespace(name="robot"), "t")
        check(abs(float(st[0]) - 2.0) < 1e-6 and abs(float(st[1]) + 1.0) < 1e-6,
              f"stroke: swept back +2.0, dragged forward -1.0 -> {[round(float(x), 2) for x in st]}")
        mod._wheel_force = lambda e, s: torch.tensor([[0.0, 0, 0, 0], [0.0, 0, 30, 0]])
        fake.command_manager = SimpleNamespace(get_command=lambda n: torch.tensor([[5.0, 0, 0], [5.0, 0, 0]]))
        check(p13.no_wheel_down13(fake, "s").tolist() == [1.0, 0.0], "flight penalty only with no wheel down")
    finally:
        mod._wheel_force, mod._axle_vx_b, mod._gate = saved

    # ------------------------------------------------------------------ 5
    print("5. warm start and export")
    twist = env.command_manager.get_term("twist")
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    if WARM.is_file():
        sd = torch.load(WARM, map_location="cpu", weights_only=False)["actor_state_dict"]
        res = model.load_state_dict(sd, strict=False)
        check(not res.unexpected_keys and not [k for k in res.missing_keys if "mirror" not in k],
              f"p8_4400_mirror loads (missing {res.missing_keys[:3]}, unexpected {res.unexpected_keys[:3]})")
    else:
        check(False, f"warm-start checkpoint {WARM} present")
    model.set_mirror_maps(mirror_maps_from_env(env, model._mirror_groups))
    model.eval()
    jit = torch.jit.script(model.as_jit().to(env.device))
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
