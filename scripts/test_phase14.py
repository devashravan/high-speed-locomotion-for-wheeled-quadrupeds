"""Phase14 checks on a live env (CPU is fine; on a GPU TF32 is switched off for the export check).

    python scripts/test_phase14.py
    python scripts/test_phase14.py --device cuda:0 --num_envs 256

1. config: + curbs (9 types), stance / height / drive / COT weights, stacked-payload event after
   base_inertia, near-speed commands 0.5, penalties final from iteration 0, PPO entropy 0.0003,
   noise caps 0.35 / 0.25
2. curb tile: flat-topped decks 4-12 cm by difficulty, sharp edges, flat spawn platform
3. geometry terms: zero in the calibrated stance; narrowed / tucked / crowded legs pay the right
   amount; ride-height target 0.44 m standing, 0.38 m from 6 m/s
4. live env: all rewards finite; stacked payload puts the CoM in a corner and up
5. warm start: p13_3500 loads with no missing keys; limits carried by terrain name; noise moved
   inside the caps; TorchScript (clock + mirror) == model
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FAIL: list[str] = []
WARM = ROOT / "runs/p13_3500/model_3500.pt"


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

    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase13_env_cfg import SHARE_13
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase14_env_cfg import SHARE_14, dhav1w_phase14_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase14_rl_cfg import (
        carry_by_name, dhav1w_phase14_runner_cfg, std_inside_caps)
    from xterra_loco.mjlab.tasks.velocity.mdp import phase14 as p14
    from xterra_loco.mjlab.terrains.curb_terrain import HfCurbTerrainCfg, curb_heights

    # ------------------------------------------------------------------ 1
    print("1. config")
    cfg = dhav1w_phase14_env_cfg(stage=7)
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    check(names == list(SHARE_14) and "curbs" in names and gen.num_cols == len(names), f"terrain types {names}")
    check(abs(sum(v.proportion for v in gen.sub_terrains.values()) - 1.0) < 1e-9, "shares sum to 1")
    R = cfg.rewards
    check("base_height" not in R and R["ride_height"].weight < 0, "ride height by speed replaces base_height")
    check(all(R[k].weight < 0 for k in ("stance_width", "front_support", "leg_clearance")), "stance terms negative")
    check(R["self_collision"].weight == -10.0 and R["stance_stroke"].weight == 2.0
          and R["leg_torque_reserve"].weight == -1.5, "self-collision -10, stroke 2.0, torque reserve -1.5")
    ev = list(cfg.events)
    check(ev.index("stacked_payload") > ev.index("base_inertia")
          and cfg.events["stacked_payload"].params["asset_cfg"].body_names == ("base",),
          "stacked payload runs after base_inertia on the base body")
    check(cfg.commands["twist"].rel_near_envs == 0.5, "half of mid-episode segments near the robot's speed")
    ps = cfg.curriculum["penalty_stages"].params
    check(ps["hold_iters"] == 0, "penalties at final strength from iteration 0")
    check("curbs" in cfg.curriculum["terrain_sampler"].params["base_shares"]
          and "curbs" in cfg.curriculum["speed_levels"].params["seed_by_terrain"], "curbs in sampler and exam")
    rcfg = dhav1w_phase14_runner_cfg()
    check(rcfg.algorithm.entropy_coef == 0.0003 and rcfg.experiment_name.endswith("phase14")
          and rcfg.actor.distribution_cfg["std_range"][1] == 0.35, "PPO entropy 0.0003, std cap 0.35")
    play = dhav1w_phase14_env_cfg(play=True, stage=7)
    check(not play.curriculum and "ride_height" in play.rewards, "play env builds")

    # ------------------------------------------------------------------ 2
    print("2. curb tile")
    ct = HfCurbTerrainCfg(size=(10.0, 10.0))
    for d, lo, hi in ((0.0, 0.032, 0.04), (1.0, 0.096, 0.12)):
        h = curb_heights(ct, d, np.random.default_rng(0))
        tops = h[h > 1e-6]
        check(tops.size > 0 and lo - 1e-9 <= tops.min() and tops.max() <= hi + 1e-9,
              f"difficulty {d}: deck tops {tops.min():.3f}-{tops.max():.3f} m")
    hs = 0.05                                     # curb_heights' raster cell
    mid = h.shape[0] // 2
    plat = int(0.5 * ct.platform_width / hs)
    check(bool((h[mid - plat: mid + plat] == 0).all()), "flat spawn platform")
    check(bool((h[0] == 0).all()) and bool((h[-1] == 0).all()), "tile edges at z = 0")
    col = h[:, 0]
    jumps = np.abs(np.diff(col))
    check(bool((jumps[jumps > 0] > 0.09).all()), "deck edges are one-cell steps (sharp)")
    check(bool((h == h[:, :1]).all()), "decks span the full width")
    import mujoco
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = ct.function(1.0, spec, np.random.default_rng(0))
    kinds = {g.geom.type for g in out.geometries}
    check(kinds == {mujoco.mjtGeom.mjGEOM_BOX} and len(out.geometries) > 2,
          f"curbs built from {len(out.geometries)} boxes, no heightfield (no hfield contact overflow)")

    # ------------------------------------------------------------------ 3
    print("3. geometry terms")
    mod = p14
    saved = (mod.axle_pos_b, mod._wheel_force, mod._moving)
    try:
        stand = torch.tensor([[[0.229, 0.198, -0.4], [0.229, -0.198, -0.4], [-0.308, 0.198, -0.4], [-0.308, -0.198, -0.4]]])
        run13 = torch.tensor([[[0.079, 0.157, -0.4], [0.077, -0.153, -0.4], [-0.47, 0.157, -0.4], [-0.464, -0.151, -0.4]]])
        mod._moving = lambda e, c, a, b: torch.ones(1)
        mod._wheel_force = lambda e, s: torch.tensor([[50.0, 50.0, 50.0, 50.0]])
        fake = SimpleNamespace()
        vals = {}
        for lab, pos in (("stand", stand), ("p13", run13)):
            mod.axle_pos_b = lambda e, s, pos=pos: pos
            vals[lab] = (float(p14.stance_width14(fake, None)), float(p14.front_support14(fake, None, "s")),
                         float(p14.leg_clearance14(fake, None)))
        check(vals["stand"] == (0.0, 0.0, 0.0), f"calibrated stance pays nothing {vals['stand']}")
        w, f, g = vals["p13"]
        check(abs(w - (0.023 + 0.027 + 0.023 + 0.029)) < 1e-4 and abs(f - (0.12 - 0.079)) < 1e-4 and g == 0.0,
              f"p13_3500's stance: width {w:.3f} m short, support edge {f:.3f} m short, gap ok")
        mod.axle_pos_b = lambda e, s: torch.tensor([[[0.20, 0.2, 0], [0.0, -0.2, 0], [-0.10, 0.2, 0], [-0.4, -0.2, 0]]])
        mod._wheel_force = lambda e, s: torch.tensor([[0.0, 50.0, 50.0, 50.0]])
        check(abs(float(p14.front_support14(fake, None, "s")) - 0.12) < 1e-6,
              "a swing front leg does not count as support")
        check(abs(float(p14.leg_clearance14(fake, None)) - 0.05) < 1e-6, "left front-rear gap 0.30 m pays 0.05")
    finally:
        mod.axle_pos_b, mod._wheel_force, mod._moving = saved

    class _Cmd:
        def __init__(self, vx):
            self.vx = vx

        def get_term(self, n):
            return SimpleNamespace(cfg=SimpleNamespace(default_height=0.44049))

        def get_command(self, n):
            return torch.tensor([[0.0, 0, 0]]) if n == "base_pose" else torch.tensor([[self.vx, 0, 0]])

    for vx, h_ok in ((0.0, 0.44049), (4.5, 0.41049), (8.0, 0.38049)):
        fake = SimpleNamespace(command_manager=_Cmd(vx), scene={
            "base_clearance": SimpleNamespace(data=SimpleNamespace(heights=torch.full((1, 4), h_ok))),
            "robot": SimpleNamespace(data=SimpleNamespace(projected_gravity_b=torch.tensor([[0.0, 0, -1]])))})
        check(float(p14.ride_height14(fake)) < 1e-10, f"ride-height target {h_ok:.3f} m at {vx} m/s")

    # ------------------------------------------------------------------ 4
    print("4. live env")
    cfg.scene.num_envs = args.num_envs
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N, n_act = env.num_envs, env.action_manager.total_action_dim
    from mjlab.managers.scene_entity_config import SceneEntityCfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.env_cfgs import AXLE_SITES
    axles = SceneEntityCfg("robot", site_names=AXLE_SITES, preserve_order=True)
    axles.resolve(env.scene)
    pos = p14.axle_pos_b(env, axles)[0]
    check(abs(float(pos[0, 1]) - 0.198) < 0.03 and float(pos[0, 0]) > 0.15 and float(pos[2, 0]) < -0.2,
          f"axles in the base frame after reset: FL ({float(pos[0, 0]):.3f}, {float(pos[0, 1]):.3f})")
    for _ in range(25):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.5)
    rm = env.reward_manager
    bad = [n for n in rm.active_terms if not bool(torch.isfinite(rm.get_term_cfg(n).func(env, **rm.get_term_cfg(n).params)).all())]
    check(not bad, f"all {len(rm.active_terms)} rewards finite {bad}")
    robot = env.scene["robot"]
    bid = robot.find_bodies(("base",))[0][0]
    m = env.sim.model
    ipos0 = m.body_ipos[:, robot.indexing.body_ids[bid]].clone()
    mass0 = m.body_mass[:, robot.indexing.body_ids[bid]].clone()
    ids = torch.arange(N, device=env.device)
    p14.stacked_payload14(env, ids, prob=1.0, asset_cfg=cfg.events["stacked_payload"].params["asset_cfg"])
    ipos = m.body_ipos[:, robot.indexing.body_ids[bid]]
    mass = m.body_mass[:, robot.indexing.body_ids[bid]]
    corner = (ipos[:, 0].abs() > 0.03) & (ipos[:, 1].abs() > 0.03)
    check(bool(corner.float().mean() > 0.9) and bool((ipos[:, 2] > ipos0[:, 2].min() + 0.05).all()),
          f"stacked payload: CoM in a corner and up ({float(ipos[:, 0].abs().mean()):.3f}, "
          f"{float(ipos[:, 1].abs().mean()):.3f}, {float(ipos[:, 2].mean()):.3f})")
    check(bool((mass > mass0.min() * 1.5).all()), f"stacked payload heavier: {float(mass0.mean()):.1f} -> {float(mass.mean()):.1f} kg")
    signs = torch.stack((ipos[:, 0] > 0, ipos[:, 1] > 0), 1).float()
    check(len({tuple(s) for s in signs.tolist()}) == 4 or N < 16, "all four corners drawn")

    # ------------------------------------------------------------------ 5
    print("5. warm start and export")
    carried = carry_by_name(list(SHARE_13), [7.0, 5.75, 6.0, 6.25, 6.0, 6.0, 6.25, 6.25], names, {"curbs": 4.0, "*": 3.0})
    check(carried == [7.0, 5.75, 6.0, 6.25, 4.0, 6.0, 6.0, 6.25, 6.25], f"limits carried by name {carried}")
    raw = torch.tensor([0.43, 0.42, 0.45, 0.40] * 4)
    s = std_inside_caps(raw, 0.35, 0.25, None)
    check(bool((s[3::4] <= 0.225 + 1e-6).all()) and bool((s[0::4] <= 0.315 + 1e-6).all()),
          f"p13_3500-like std -> {[round(float(x), 3) for x in s[:4]]}")
    twist = env.command_manager.get_term("twist")
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    if WARM.is_file():
        ck = torch.load(WARM, map_location="cpu", weights_only=False)
        res = model.load_state_dict(ck["actor_state_dict"], strict=False)
        check(not res.unexpected_keys and not [k for k in res.missing_keys if "mirror" not in k],
              f"p13_3500 loads (missing {res.missing_keys[:3]}, unexpected {res.unexpected_keys[:3]})")
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        check(grid is not None and len(grid) == len(SHARE_13), f"p13_3500 speed grid {grid}")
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
