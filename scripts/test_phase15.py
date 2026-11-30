"""Phase15 checks on a live env (CPU is fine; on a GPU TF32 is switched off for the export check).

    python scripts/test_phase15.py
    python scripts/test_phase15.py --device cuda:0 --num_envs 256

1. config: review-meeting terms (level body, constant ride height, hips at 0, wheels not behind
   the hips, lateral gap, smoother joints, leg drive from 3.8 m/s); + box blocks (10 types), wheel
   impact / knee fold, stance CaT, sweep payload event (Phase14's stacked event removed)
2. blocks tile: boxes only, heights by difficulty, spawn platform clear
3. payload: the merged trunk moves the WHOLE-ROBOT CoM exactly like the sweep's box (10 kg corner
   -> +7 / +7 / +14 cm; 25 kg corner too), same inertia as MuJoCo's two-body model
4. terms: knee fold, wheel impact, body level, hips, wheels-behind-hips, lateral gap and the stance
   CaT pay the right amounts; the calibrated stance pays nothing; p14_1500's running stance (measured
   in the sweep) pays and hits the constraint after the ramp
5. live env: all rewards finite; payload event draws 6-25 kg; obs / actions unchanged
6. warm start: p14_1500 loads; limits carried by terrain name (blocks 3.0); TorchScript == model
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FAIL: list[str] = []
WARM = ROOT / "runs/p14_1500/model_1500.pt"
XML = ROOT / "xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml"
DEFAULT_Q = [0, 0.65, -1.44, 0, 0, 0.65, -1.44, 0, 0, 0.87, -1.38, 0, 0, 0.87, -1.38, 0]


def check(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        FAIL.append(msg)


def _com_in_base(model) -> np.ndarray:
    import mujoco
    d = mujoco.MjData(model)
    d.qpos[3] = 1.0
    d.qpos[7:7 + 16] = DEFAULT_Q
    mujoco.mj_forward(model, d)
    b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    return d.xmat[b].reshape(3, 3).T @ (d.subtree_com[b] - d.xpos[b])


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

    from xterra_loco.mjlab.rl.phase10_model import MirrorPhaseAdaptiveModel, mirror_maps_from_env
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase14_env_cfg import SHARE_14
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase15_env_cfg import SHARE_15, dhav1w_phase15_env_cfg
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase15_rl_cfg import (
        carry_by_name, dhav1w_phase15_runner_cfg)
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase15_env_cfg import SEED_15
    from xterra_loco.mjlab.tasks.velocity.mdp import phase14 as p14
    from xterra_loco.mjlab.tasks.velocity.mdp import phase15 as p15
    from xterra_loco.mjlab.terrains.block_terrain import BoxBlocksTerrainCfg, block_boxes

    # ------------------------------------------------------------------ 1
    print("1. config")
    cfg = dhav1w_phase15_env_cfg(stage=7)
    gen = cfg.scene.terrain.terrain_generator
    names = list(gen.sub_terrains)
    check(names == list(SHARE_15) and "blocks" in names and gen.num_cols == len(names), f"terrain types {names}")
    check(abs(sum(v.proportion for v in gen.sub_terrains.values()) - 1.0) < 1e-9, "shares sum to 1")
    R = cfg.rewards
    check(R["wheel_impact"].weight < 0 and R["knee_fold"].weight < 0, "wheel impact and knee fold penalties")
    check(all(R[k].weight < 0 for k in ("stance_width", "front_support", "leg_clearance", "ride_height")),
          "Phase14 stance / height terms kept")
    cat = R["cat_constraints"]
    check(cat.func is p15.cat15 and cat.params["cat_max"] == 0.05 and cat.params["cat_max15"] == 0.06
          and min(cat.params[k] for k in ("p_hip", "p_front", "p_gap")) > 0, "stance CaT (hip, front, gap) on top of the tilt CaT")
    check("joint_deviation_hip" not in R and all(R[k].weight < 0 for k in ("body_level", "hip_zero", "behind_hip", "lateral_gap")),
          "review: body level, hips at 0, wheels not behind hips, lateral gap")
    check(R["ride_height"].params["drop"] == 0.0, "ride height held at stance height at every speed")
    check(R["stance_width"].params["v0"] == 0.0 and R["leg_clearance"].params["v1"] == 0.05, "stance terms from 0.05 m/s")
    check(R["action_rate"].params["relax"] == 0.4 and R["smoothness"].params["relax"] == 0.4
          and cfg.curriculum["penalty_stages"].params["schedule"]["action_rate"]["relax"] == (0.4, 0.4),
          "smoothness relaxed 40 % at speed (term and stage schedule)")
    check(all(R[k].params["v0"] == 3.8 for k in ("stance_stroke", "swing_protraction", "wheel_air_time")),
          "leg-drive rewards from 3.8 m/s")
    ev = list(cfg.events)
    check("stacked_payload" not in ev and ev.index("sweep_payload") > ev.index("base_inertia")
          and cfg.events["sweep_payload"].params["asset_cfg"].body_names == ("base",),
          "sweep payload replaces the stacked event, after base_inertia, on the base body")
    check("blocks" in cfg.curriculum["terrain_sampler"].params["base_shares"]
          and cfg.curriculum["speed_levels"].params["seed_by_terrain"]["blocks"] == 3.0, "blocks in sampler and exam")
    rcfg = dhav1w_phase15_runner_cfg()
    check(rcfg.algorithm.entropy_coef == 0.0003 and rcfg.experiment_name.endswith("phase15")
          and rcfg.actor.distribution_cfg["std_range"][1] == 0.35 and rcfg.max_iterations == 2000,
          "PPO entropy 0.0003, std cap 0.35, 2000 iterations")
    play = dhav1w_phase15_env_cfg(play=True, stage=7)
    check(not play.curriculum and "knee_fold" in play.rewards, "play env builds")

    # ------------------------------------------------------------------ 2
    print("2. blocks tile")
    bt = BoxBlocksTerrainCfg(size=(24.0, 24.0))
    for d, hi in ((0.0, 0.05), (1.0, 0.12)):
        bx = block_boxes(bt, d, np.random.default_rng(0))
        hs = np.array([b[4] for b in bx])
        check(len(bx) > 100 and hs.max() <= hi + 1e-9 and hs.min() >= 0.5 * hi - 1e-9,
              f"difficulty {d}: {len(bx)} blocks, {hs.min():.3f}-{hs.max():.3f} m")
    plat = 0.5 * bt.platform_width
    check(all(abs(cx) - 0.5 * sx >= plat - 1e-9 or abs(cy) - 0.5 * sy >= plat - 1e-9 for cx, cy, sx, sy, _ in bx),
          "spawn platform clear")
    sides = np.array([[b[2], b[3]] for b in bx])
    check(sides.min() >= 0.3 and sides.max() <= 0.6, "blocks 0.3-0.6 m on a side (sweep)")
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = bt.function(1.0, spec, np.random.default_rng(0))
    kinds = {g.geom.type for g in out.geometries}
    check(kinds == {mujoco.mjtGeom.mjGEOM_BOX}, f"blocks built from {len(out.geometries)} boxes (vertical faces, no hfield)")

    # ------------------------------------------------------------------ 3
    print("3. payload == the sweep's")
    sys.path.insert(0, str(ROOT / "scripts"))
    base_model = mujoco.MjModel.from_xml_path(str(XML))
    bid = mujoco.mj_name2id(base_model, mujoco.mjtObj.mjOBJ_BODY, "base")
    com0 = _com_in_base(base_model)
    check(np.allclose(com0, p15.ROBOT_COM_B, atol=2e-4) and abs(base_model.body_subtreemass[bid] - p15.ROBOT_MASS) < 1e-3,
          f"robot CoM in base {np.round(com0, 4)}, mass {base_model.body_subtreemass[bid]:.3f}")
    try:                                          # the sweep's own construction
        from eval_scenario_dhav1w import load_scene
    except Exception:                             # same construction if the eval script is absent
        def load_scene(path, kg, pos):
            sp = mujoco.MjSpec.from_file(str(path))
            body = sp.body("base").add_body(name="eval_payload", pos=[float(v) for v in pos])
            g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(p15.PAYLOAD_HALF),
                              contype=0, conaffinity=0, group=1)
            g.mass = float(kg)
            return sp.compile()
    for kg, shift in ((10.0, (0.07, 0.07, 0.14)), (25.0, (0.07, 0.07, 0.14)), (15.0, (-0.07, 0.0, 0.0))):
        p = np.asarray(p15.ROBOT_COM_B) + np.asarray(shift) * (p15.ROBOT_MASS + kg) / kg
        T = lambda a: torch.tensor(np.asarray(a, dtype=np.float64)).unsqueeze(0)
        mass, ipos, inertia, iquat = p15.combine_payload(
            T(base_model.body_mass[bid]).squeeze(0).view(1), T(base_model.body_ipos[bid]), T(base_model.body_inertia[bid]),
            T(base_model.body_iquat[bid]), T(kg).view(1), T(p))
        merged = mujoco.MjModel.from_xml_path(str(XML))
        merged.body_mass[bid] = float(mass[0])
        merged.body_ipos[bid] = ipos[0].numpy()
        merged.body_inertia[bid] = inertia[0].numpy()
        merged.body_iquat[bid] = iquat[0].numpy()
        mujoco.mj_setConst(merged, mujoco.MjData(merged))   # subtree masses (training: set_const recompute)
        got = _com_in_base(merged) - com0
        ref_model = load_scene(str(XML), kg, p)
        ref = _com_in_base(ref_model) - com0
        # inertia of the whole robot about its CoM at the default stance, merged vs two-body
        def inert(mdl):
            d = mujoco.MjData(mdl)
            d.qpos[3] = 1.0
            d.qpos[7:7 + 16] = DEFAULT_Q
            mujoco.mj_forward(mdl, d)
            M = np.zeros((mdl.nv, mdl.nv))
            mujoco.mj_fullM(mdl, d, M)
            return M[3:6, 3:6]
        dI = np.abs(inert(merged) - inert(ref_model)).max()
        check(np.allclose(got, shift, atol=2e-3) and np.allclose(got, ref, atol=1e-6) and dI < 1e-6,
              f"{kg:g} kg shift {tuple(shift)}: merged {np.round(got, 4)}, sweep model {np.round(ref, 4)}, "
              f"|dI| {dI:.1e}")

    # ------------------------------------------------------------------ 4
    print("4. terms")
    fake = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
        joint_pos=torch.tensor([[-1.44, -1.44, -2.65, -2.90]])))})
    kf = float(p15.knee_fold15(fake, asset_cfg=SimpleNamespace(name="robot", joint_ids=slice(None))))
    check(abs(kf - (0.10 + 0.35)) < 1e-6, f"knee fold: -2.65 / -2.90 rad pay {kf:.2f} rad, standing pays 0")
    saved_wf = p15._wheel_force
    try:
        p15._wheel_force = lambda e, s: torch.tensor([[500.0, 8564.0, 2500.0, 0.0]])
        wi = float(p15.wheel_impact15(None, "s"))
        check(abs(wi - (10.0 + (2500 - 700) / 700)) < 1e-4, f"wheel impact: 8.5 kN (capped at 10) + 2.5 kN pay {wi:.2f}")
    finally:
        p15._wheel_force = saved_wf
    # axle positions in the base frame (FL, FR, RL, RR): standing, and p14_1500 above 3 m/s (measured)
    stand = torch.tensor([[[0.229, 0.198, -0.4], [0.229, -0.198, -0.4], [-0.307, 0.198, -0.4], [-0.307, -0.198, -0.4]]])
    run14 = torch.tensor([[[0.066, 0.118, -0.4], [0.066, -0.118, -0.4], [-0.445, 0.118, -0.4], [-0.445, -0.118, -0.4]]])
    hips = SimpleNamespace(name="robot", joint_ids=slice(None))
    saved = (p14.axle_pos_b, p15._wheel_force, p15.cat_constraints, p15._ramp)
    try:
        p15._wheel_force = lambda e, s: torch.tensor([[50.0, 50.0, 50.0, 50.0]])
        p15.cat_constraints = lambda env, **kw: torch.zeros(1)
        p15._ramp = lambda env, n: 1.0
        vals = {}
        for lab, pos, hq in (("stand", stand, 0.0), ("p14_1500", run14, 0.24)):
            p14.axle_pos_b = lambda e, s, pos=pos: pos
            env_f = SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
                joint_pos=torch.tensor([[hq, -hq, hq, -hq]])))})
            vals[lab] = (float(p15.behind_hip15(env_f, None, "s")), float(p15.lateral_gap15(env_f, None)),
                         float(p15.hip_zero15(env_f, hips)), float(p15.cat15(env_f, None, "s", hip_cfg=hips)))
        check(vals["stand"] == (0.0, 0.0, 0.0, 0.0), f"calibrated stance pays nothing {vals['stand']}")
        bh, gap, hz, cat = vals["p14_1500"]
        want_bh = 2 * ((0.224 - 0.05) - 0.066) + 2 * ((-0.224 - 0.15) + 0.445)
        check(abs(bh - want_bh) < 1e-5, f"p14_1500 at speed: wheels behind hips {bh:.3f} m (front 0.108 x2, rear 0.071 x2)")
        check(abs(gap - 2 * (0.32 - 0.236)) < 1e-5, f"p14_1500 at speed: lateral gap short {gap:.3f} m")
        check(abs(hz - 4 * 0.24 ** 2) < 1e-6, f"hips 0.24 rad in pay {hz:.3f} rad^2")
        check(abs(cat - 0.03 * (0.28 - 0.236) / 0.06) < 1e-5,
              f"p14_1500's running stance hits the CaT: {cat:.4f} (gap 0.236 m < 0.28; front 0.108 m behind -> 0.017)")
        p15._wheel_force = lambda e, s: torch.tensor([[0.0, 0.0, 50.0, 50.0]])
        check(abs(float(p15.behind_hip15(env_f, None, "s")) - 2 * ((-0.224 - 0.15) + 0.445)) < 1e-5,
              "a swinging front wheel behind the hip does not count")
        p15._ramp = lambda env, n: 0.0
        check(float(p15.cat15(env_f, None, "s", hip_cfg=hips)) == 0.0, "stance CaT off before the ramp")
    finally:
        p14.axle_pos_b, p15._wheel_force, p15.cat_constraints, p15._ramp = saved
    import math
    lev = lambda deg_p, deg_r: float(p15.body_level15(SimpleNamespace(scene={"robot": SimpleNamespace(data=SimpleNamespace(
        projected_gravity_b=torch.tensor([[math.sin(math.radians(deg_p)), math.sin(math.radians(deg_r)), -1.0]])))})))
    check(lev(1.5, 1.0) == 0.0 and abs(lev(5.0, 0.0) - math.radians(3.0)) < 1e-4,
          f"body level: 1.5 deg free, 5 deg nose-down pays {lev(5.0, 0.0):.4f} rad")

    # ------------------------------------------------------------------ 5
    print("5. live env")
    cfg.scene.num_envs = args.num_envs
    t0 = time.time()
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    obs, _ = env.reset()
    N, n_act = env.num_envs, env.action_manager.total_action_dim
    check(obs["actor"].shape[-1] == 1440 and n_act == 16, f"actor obs {tuple(obs['actor'].shape)}, {n_act} actions")
    print(f"       env built in {time.time() - t0:.1f} s, {env.sim.model.ngeom} geoms")
    t0 = time.time()
    for _ in range(25):
        obs, *_ = env.step(torch.randn(N, n_act, device=env.device) * 0.5)
    print(f"       25 steps in {time.time() - t0:.1f} s")
    rm = env.reward_manager
    bad = [n for n in rm.active_terms if not bool(torch.isfinite(rm.get_term_cfg(n).func(env, **rm.get_term_cfg(n).params)).all())]
    check(not bad, f"all {len(rm.active_terms)} rewards finite {bad}")
    check(hasattr(env, "_xt_cat_delta") and bool((env._xt_cat_delta <= 0.06 + 1e-6).all()), "CaT delta written, <= 0.06")
    robot = env.scene["robot"]
    b = robot.indexing.body_ids[robot.find_bodies(("base",))[0][0]]
    m = env.sim.model
    mass0 = float(base_model.body_mass[bid])
    p15.sweep_payload15(env, torch.arange(N, device=env.device), prob=1.0,
                        asset_cfg=cfg.events["sweep_payload"].params["asset_cfg"])
    add = m.body_mass[:, b] - mass0
    check(bool((add >= 6 - 1e-3).all()) and bool((add <= 25 + 1e-3).all()) and float(add.max()) > 12,
          f"payload 6-25 kg drawn: {float(add.min()):.1f}-{float(add.max()):.1f} kg")
    up = m.body_ipos[:, b, 2] - float(base_model.body_ipos[bid][2])
    frac_up = float((up > 0.05).float().mean())
    check(0.5 < frac_up < 0.95, f"payload CoM well above the trunk's in {frac_up:.0%} of draws "
          "(corner / z-only; x- or y-only draws sit at the robot CoM height, as in the sweep)")
    for _ in range(5):
        obs, *_ = env.step(torch.zeros(N, n_act, device=env.device))
    check(bool(torch.isfinite(obs["actor"]).all()), "steps fine with the payload")

    # ------------------------------------------------------------------ 6
    print("6. warm start and export")
    carried = carry_by_name(list(SHARE_14), [7.0, 5.75, 6.0, 6.25, 1.0, 6.0, 6.0, 6.25, 6.25], list(SHARE_15), SEED_15)
    check(carried == [7.0, 5.75, 6.0, 6.25, 1.0, 3.0, 6.0, 6.0, 6.25, 6.25], f"limits carried by name {carried}")
    twist = env.command_manager.get_term("twist")
    acfg = dataclasses.asdict(rcfg.actor)
    acfg.pop("class_name")
    for k in ("cnn_cfg", "rnn_type", "rnn_hidden_dim", "rnn_num_layers"):
        if acfg.get(k) is None:
            acfg.pop(k, None)
    obs, _ = env.reset()
    td = TensorDict({k: v for k, v in obs.items()}, batch_size=[N])
    model = MirrorPhaseAdaptiveModel(td, {"actor": ["actor"]}, "actor", n_act, **acfg).to(env.device)
    if WARM.is_file():
        ck = torch.load(WARM, map_location="cpu", weights_only=False)
        res = model.load_state_dict(ck["actor_state_dict"], strict=False)
        check(not res.unexpected_keys and not [k for k in res.missing_keys if "mirror" not in k],
              f"p14_1500 loads (missing {res.missing_keys[:3]}, unexpected {res.unexpected_keys[:3]})")
        grid = (ck.get("xt_curriculum") or {}).get("_xt_speed_grid")
        check(grid is not None and len(grid) == len(SHARE_14), f"p14_1500 speed grid {grid}")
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
