"""Phase16 checks on a live env (CPU is fine; on a GPU TF32 is switched off for the export check).

    python scripts/test_phase16.py
    python scripts/test_phase16.py --device cuda:0 --num_envs 256 --warm logs/.../model_1000.pt

1. config: every tile's tallest feature <= 10 cm (curbs / blocks were 12); payload <= 20 kg (was
   25), 50 % on rough tiles; leg drive from 3.3 m/s; relaxed instant front rule + stride-averaged
   rule + touchdown reach; level body 1 deg at low speed; sprint-first sampler; PPO entropy 0.0005,
   leg std floor 0.20, 6000 iterations
2. terms: the front rule allows 5 cm slow and 12 cm fast; the stride average tracks grounded steps
   only and resets with the episode; touchdown reach pays where the wheel LANDS, per step (no pay
   for more landings); body level deadband 1 deg slow / 2 deg fast; the CaT front part relaxes too
3. sampler: sprint mix to iteration 1500, full mix from 2000, halfway at 1750
4. live env: rewards finite; payload only on rough tiles when asked, 6-20 kg; blocks <= 10 cm
5. warm start (``--warm``): the checkpoint loads, limits carried by name; TorchScript == model
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FAIL: list[str] = []


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def _default_warm() -> Path:
    for p in [ROOT / "runs/p15_1000/model_1000.pt",
              *sorted((ROOT / "logs/him_rsl_rl/mjlab/dhav1w/phase15").glob("*_p15/model_1000.pt"))[::-1]]:
        if p.is_file():
            return p
    return ROOT / "runs/p15_1000/model_1000.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warm", default=os.environ.get("WARM") or str(_default_warm()))
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    from mjlab.envs import ManagerBasedRlEnv
    from tensordict import TensorDict

    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase16_env_cfg as e16
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase15_env_cfg import SHARE_15
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase16_rl_cfg import (
        carry_by_name, dhav1w_phase16_runner_cfg, std_floor16)
    from xterra_loco.mjlab.tasks.velocity.mdp import phase14 as p14
    from xterra_loco.mjlab.tasks.velocity.mdp import phase15 as p15
    from xterra_loco.mjlab.tasks.velocity.mdp import phase16 as p16
    from xterra_loco.mjlab.terrains.block_terrain import block_boxes

    # ------------------------------------------------------------------ 1
    print("1. config")
    cfg = e16.dhav1w_phase16_env_cfg(stage=7)
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    check(names == list(SHARE_15), f"same 10 tiles as Phase15 {names}")
    tall = {}
    for n, sub in gen.sub_terrains.items():
        for f in e16.HEIGHT_FIELDS:
            r = getattr(sub, f, None)
            if isinstance(r, (tuple, list)) and len(r) == 2:
                tall[n] = max(tall.get(n, 0.0), float(r[1]))
    check(max(tall.values()) <= 0.10 + 1e-9 and tall.get("blocks") == 0.10 and tall.get("curbs") == 0.10,
          "tallest feature per tile <= 10 cm: " + ", ".join(f"{k} {v * 100:.0f}" for k, v in tall.items()))
    R = cfg.rewards
    check(all(R[k].params["v0"] == 3.3 for k in ("stance_stroke", "swing_protraction", "wheel_air_time"))
          and R["stance_stroke"].weight == 2.5, "leg drive from 3.3 m/s, stroke 2.5")
    check(R["behind_hip"].func is p16.behind_hip16 and R["behind_hip"].params["front_back_fast"] == 0.12
          and R["front_avg"].func is p16.front_avg16 and R["front_avg"].weight < 0
          and R["touchdown_reach"].func is p16.touchdown_reach16 and R["touchdown_reach"].weight > 0,
          "front rule relaxed at speed + stride-averaged rule + touchdown reach")
    cat = R["cat_constraints"]
    check(cat.func is p16.cat16 and cat.params["front_back_fast"] == 0.12 and cat.params["cat_max15"] == 0.06
          and cat.params["stance_ramp_steps"] == 0, "stance CaT with the relaxed front rule, no ramp (warm start)")
    check(R["body_level"].func is p16.body_level16 and abs(R["body_level"].params["deadband_slow"] - math.radians(1)) < 1e-6,
          "level body: 1 deg deadband at low speed")
    check(all(k in R for k in ("hip_zero", "lateral_gap", "knee_fold", "wheel_impact")), "Phase15 gate terms kept")
    pay = cfg.events["sweep_payload"]
    check(pay.func is p16.sweep_payload16 and max(b[1] for b in pay.params["kg_bands"]) == 20.0
          and all(pay.params["prob_by_terrain"][n] == 0.5 for n in e16.ROUGH_16), "payload <= 20 kg, 50 % on rough tiles")
    ts = cfg.curriculum["terrain_sampler"]
    check(ts.func is p16.terrain_sampler16 and ts.params["sprint_shares"]["flat"] == 0.70
          and ts.params["sprint_until"] == 1500 and ts.params["blend_until"] == 2000, "sprint mix first, full mix from 2000")
    rcfg = dhav1w_phase16_runner_cfg()
    check(rcfg.algorithm.entropy_coef == 0.0005 and rcfg.max_iterations == int(os.environ.get("XT16_ITERS", 6000)) and std_floor16()[0] == 0.20
          and rcfg.experiment_name.endswith("phase16"), f"PPO entropy 0.0005, leg std floor 0.20, {rcfg.max_iterations} iterations")
    play = e16.dhav1w_phase16_env_cfg(play=True, stage=7)
    check(not play.curriculum and "front_avg" in play.rewards, "play env builds")

    # ------------------------------------------------------------------ 2
    print("2. terms")
    # axle positions in the base frame (FL, FR, RL, RR)
    stand = torch.tensor([[[0.229, 0.198, -0.4], [0.229, -0.198, -0.4], [-0.307, 0.198, -0.4], [-0.307, -0.198, -0.4]]])
    end_push = torch.tensor([[[0.124, 0.198, -0.4], [0.124, -0.198, -0.4], [-0.307, 0.198, -0.4], [-0.307, -0.198, -0.4]]])

    def fake(vx, ep=10):
        return SimpleNamespace(
            command_manager=SimpleNamespace(get_command=lambda n: torch.tensor([[vx, 0.0, 0.0]])),
            episode_length_buf=torch.tensor([ep]), step_dt=0.02,
            scene={"robot": SimpleNamespace(data=SimpleNamespace(
                joint_pos=torch.zeros(1, 4), projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]])))})

    saved = (p14.axle_pos_b, p15._wheel_force, p16.cat_constraints, p16._ramp)
    try:
        p15._wheel_force = lambda e, s: torch.tensor([[50.0, 50.0, 50.0, 50.0]])
        p16.cat_constraints = lambda env, **kw: torch.zeros(1)
        p16._ramp = lambda env, n: 1.0
        p14.axle_pos_b = lambda e, s: end_push           # front axles 10 cm behind their hips
        slow, fast = fake(2.0), fake(6.0)
        bs, bf = float(p16.behind_hip16(slow, None, "s", "c")), float(p16.behind_hip16(fast, None, "s", "c"))
        check(abs(bs - 2 * 0.05) < 1e-5 and bf == 0.0, f"front 10 cm behind: pays {bs:.3f} m at 2 m/s, {bf:.3f} at 6 m/s")
        hips = SimpleNamespace(name="robot", joint_ids=slice(None))
        cs = float(p16.cat16(slow, None, "s", "c", hip_cfg=hips, gap_cat=0.0))
        cf = float(p16.cat16(fast, None, "s", "c", hip_cfg=hips, gap_cat=0.0))
        check(cs < 1e-6 and cf < 1e-6, f"10 cm behind stays inside the CaT's free band (slow {cs}, fast {cf})")
        p14.axle_pos_b = lambda e, s: stand
        check(float(p16.behind_hip16(slow, None, "s", "c")) == 0.0, "calibrated stance pays nothing")

        # stride average: grounded steps 10 cm behind -> EMA -> pays past 5 cm; swing steps ignored
        env = fake(6.0)
        p14.axle_pos_b = lambda e, s: end_push
        for _ in range(100):
            v = float(p16.front_avg16(env, None, "s"))
        check(abs(v - 2 * 0.05) < 2e-3, f"always 10 cm behind: average pays {v:.3f} m (2 x 5 cm)")
        p15._wheel_force = lambda e, s: torch.tensor([[0.0, 0.0, 50.0, 50.0]])
        p14.axle_pos_b = lambda e, s: stand
        v2 = float(p16.front_avg16(env, None, "s"))
        check(abs(v2 - v) < 1e-6, "swing steps do not move the average")
        env.episode_length_buf = torch.tensor([1])
        check(float(p16.front_avg16(env, None, "s")) == 0.0, "average resets with the episode")

        # touchdown reach: lands 12 cm ahead -> pays 0.12 x 2 per step afterwards, not per landing
        env = fake(6.0)
        ahead = stand.clone()
        ahead[:, :2, 0] = 0.224 + 0.12
        p14.axle_pos_b = lambda e, s: ahead
        p15._wheel_force = lambda e, s: torch.tensor([[0.0, 0.0, 50.0, 50.0]])
        p16.touchdown_reach16(env, None, "s", "c")
        p15._wheel_force = lambda e, s: torch.tensor([[50.0, 50.0, 50.0, 50.0]])
        r1 = float(p16.touchdown_reach16(env, None, "s", "c", alpha=1.0))
        r2 = float(p16.touchdown_reach16(env, None, "s", "c", alpha=1.0))
        check(abs(r1 - 0.24) < 1e-5 and abs(r2 - 0.24) < 1e-5, f"landing 12 cm ahead pays {r1:.2f} and keeps paying {r2:.2f}")
        check(float(p16.touchdown_reach16(fake(2.0), None, "s", "c")) == 0.0, "no reach pay below 3.3 m/s")
    finally:
        p14.axle_pos_b, p15._wheel_force, p16.cat_constraints, p16._ramp = saved

    def lev(deg, vx):
        e = fake(vx)
        e.scene["robot"].data.projected_gravity_b = torch.tensor([[math.sin(math.radians(deg)), 0.0, -1.0]])
        return float(p16.body_level16(e, "c"))

    check(abs(lev(2.5, 0.5) - math.radians(1.5)) < 1e-4 and abs(lev(2.5, 4.0) - math.radians(0.5)) < 1e-4,
          f"2.5 deg nose-down pays {lev(2.5, 0.5):.4f} rad at 0.5 m/s, {lev(2.5, 4.0):.4f} at 4 m/s")

    # ------------------------------------------------------------------ 3
    print("3. sampler")
    full, sprint = dict(SHARE_15), dict(e16.SPRINT_16)
    b0, b1, bh = (p16.blend_shares(sprint, full, w) for w in (0.0, 1.0, 0.5))
    check(abs(b0["flat"] - 0.70) < 1e-9 and abs(b1["flat"] - full["flat"]) < 1e-9
          and abs(bh["flat"] - (0.70 + full["flat"]) / 2) < 1e-9 and abs(sum(bh.values()) - 1) < 1e-9,
          f"flat share 0.70 -> {full['flat']} (halfway {bh['flat']:.3f})")
    boxes = block_boxes(gen.sub_terrains["blocks"], 1.0, np.random.default_rng(0))
    hmax = max(float(b[4]) for b in boxes) if len(boxes) else 0.0
    check(0.0 < hmax <= 0.10 + 1e-9, f"blocks at full difficulty: tallest {hmax * 100:.1f} cm")

    # ------------------------------------------------------------------ 4
    print("4. live env")
    cfg.scene.num_envs = args.num_envs
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N, n_act = env.num_envs, env.action_manager.total_action_dim
    check(obs["actor"].shape[-1] == 1440 and n_act == 16, f"actor obs {tuple(obs['actor'].shape)}, {n_act} actions")
    print(f"       env built in {time.time() - t0:.1f} s, {env.sim.model.ngeom} geoms")
    for _ in range(25):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.5)
    rm = env.reward_manager
    bad = [n for n in rm.active_terms if not bool(torch.isfinite(rm.get_term_cfg(n).func(env, **rm.get_term_cfg(n).params)).all())]
    check(not bad, f"all {len(rm.active_terms)} rewards finite {bad}")
    robot = env.scene["robot"]
    b = robot.indexing.body_ids[robot.find_bodies(("base",))[0][0]]
    m = env.sim.model
    mass0 = 8.079                        # trunk mass in xmls/dhav1w.xml
    m.body_mass[:, b] = mass0
    types = env.scene.terrain.terrain_types.long()
    rough_ids = [names.index(n) for n in e16.ROUGH_16]
    on_rough = torch.isin(types, torch.tensor(rough_ids, device=types.device))
    p16.sweep_payload16(env, torch.arange(N, device=env.device), prob=0.0,
                        prob_by_terrain={n: 1.0 for n in e16.ROUGH_16}, kg_bands=e16.PAYLOAD_KG_16,
                        asset_cfg=cfg.events["sweep_payload"].params["asset_cfg"])
    add = m.body_mass[:, b] - mass0
    loaded = add > 1e-3
    check(bool((loaded == on_rough).all()), f"payload exactly on the {int(on_rough.sum())} robots on rough tiles")
    if bool(loaded.any()):
        check(float(add[loaded].min()) >= 6 - 1e-3 and float(add[loaded].max()) <= 20 + 1e-3,
              f"payload {float(add[loaded].min()):.1f}-{float(add[loaded].max()):.1f} kg (<= 20)")
    for _ in range(5):
        obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    check(bool(torch.isfinite(obs["actor"]).all()), "steps fine with the payload")

    # ------------------------------------------------------------------ 5
    print("5. warm start and export")
    carried = carry_by_name(list(SHARE_15), [6.5, 5.5, 5.75, 6.25, 2.25, 3.0, 5.75, 5.75, 6.25, 6.25],
                            names, e16.SEED_16)
    check(carried == [6.5, 5.5, 5.75, 6.25, 2.25, 3.0, 5.75, 5.75, 6.25, 6.25], f"limits carried by name {carried}")
    twist = env.command_manager.get_term("twist")
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    obs, _ = env.reset()
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    warm = Path(args.warm)
    if warm.is_file():
        ck = torch.load(warm, map_location="cpu", weights_only=False)
        res = model.load_state_dict(ck["actor_state_dict"], strict=False)
        check(not res.unexpected_keys and not [k for k in res.missing_keys if "mirror" not in k],
              f"{warm.name} loads (missing {res.missing_keys[:3]}, unexpected {res.unexpected_keys[:3]})")
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        check(grid is not None and len(grid) == len(SHARE_15), f"warm-start speed grid has 10 tiles: {grid}")
    else:
        check(False, f"warm-start checkpoint {warm} present (pass --warm)")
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
