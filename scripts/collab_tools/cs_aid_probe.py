"""Mechanical acceptance probe of the turning aid (ChatGPT Round 57/58), BEFORE any training. Run with XT_CS_AID=1
XT_CS_AID_FIXED=1 so the aided leg actions are built and alpha is held at 1. For each configuration (baseline = aid off,
P1-P5 = lift / lateral) and yaw command (+-0.4, +-0.8, +-1.0), N robots on the flat column, 8 s (first 1.5 s dropped):
mode "policy" = frozen JIT policy + aid; mode "legs0" = legs at zero action + aid + wheel feed-forward.
Reports yaw attainment, total reward vs the unassisted policy (yaw-linear weight 1.0), robot-robot contacts, falls,
leg-ground contact (share of robots), tilt p95, same-side wheel gap min / p1, wheel normal force on unloading vs
supporting wheels, lateral wheel slip of supporting wheels, actual vs commanded wheel offsets, body drift, and the aid
at zero command. Usage (Mars): XT_CS_AID=1 XT_CS_AID_FIXED=1 cs_aid_probe.py <model_jit.pt> [num_envs=512]"""
import importlib
import math
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
est = importlib.import_module("xterra_loco.mjlab.rl.estimator")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

assert cs.AID_ON, "run with XT_CS_AID=1 XT_CS_AID_FIXED=1"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 512
dev = "cuda:0"
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 17
cfg.scene.num_envs = N
cfg.scene.terrain.terrain_generator.num_rows = 3
cfg.commands["twist"].resampling_time_range = (1000.0, 1000.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device=dev)
pol = torch.jit.load(sys.argv[1], map_location=dev).eval()
tw = env.command_manager.get_term("twist")
robot = env.scene["robot"]
names = list(env.reward_manager.active_terms)
W, SIDE = list(est.WHEEL_ACTION_COLS), torch.tensor(est.WHEEL_SIDE, device=dev)
wheels_sensor = env.scene["wheels_ground_contact"]
CONFIGS = (("baseline", 0.0, False), ("P1 15mm", 0.015, False), ("P2 25mm", 0.025, False),
           ("P3 15mm+lat", 0.015, True), ("P4 25mm+lat", 0.025, True), ("P5 35mm+lat", 0.035, True))
CMDS = (0.4, -0.4, 0.8, -0.8, 1.0, -1.0)
STEPS, SKIP = 400, 75
wheel_geoms = cs._wheel_ids(env)                           # FL, RL, FR, RR (spacing order)
LEG_OF_GEOM = (0, 2, 1, 3)                                 # spacing order -> aid leg order FL, FR, RL, RR


def run(w, lift, lateral, mode):
    env._cs_aid_cfg.update(lift=lift, lateral=lateral, fixed=1.0 if (lift > 0 or lateral) else 0.0)
    obs, _ = env.reset()
    tw.stand_until[:] = 0.0
    tw.hold[:] = False
    tw.is_standing_env[:] = False
    tw.is_heading_env[:] = False
    tw.is_dash_env[:] = False
    tw.is_aid_ep[:] = True
    flat = env.scene.terrain.terrain_types == tw.flat_col
    c = torch.tensor([0.0, 0.0, w], device=dev)
    acc = {k: 0.0 for k in ("n", "wz", "fall", "rc", "f_un", "n_un", "f_sup", "n_sup", "slip", "n_slip", "dz_err",
                            "dz_n", "dz_cmd")}
    rew = torch.zeros(len(names), device=dev)
    touched = torch.zeros(N, dtype=torch.bool, device=dev)
    tilts, gaps = [], []
    start_xy = None
    prev = None
    act = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
    with torch.no_grad():
        for k in range(STEPS):
            tw.request[:] = c
            if mode == "policy":
                act = pol(obs["actor"])
            else:
                act.zero_()
                act[:, W] = (c[0] + SIDE * 0.1976 * c[2]) / 0.086 / 5.0
            obs, *_ = env.step(act)
            hit = env.termination_manager.get_term("cs_self_contact")
            fell = env.termination_manager.terminated & ~hit
            pw = robot.data.geom_pos_w[:, wheel_geoms]                       # [N, 4, 3] spacing order
            if k == SKIP:
                start_xy = robot.data.root_link_pos_w[:, :2].clone()
            if k > SKIP:
                m = flat & (env.episode_length_buf > SKIP)
                acc["n"] += float(m.sum())
                acc["wz"] += float(robot.data.root_link_ang_vel_b[m, 2].sum())
                acc["fall"] += float((fell & flat).sum())
                acc["rc"] += float((hit & flat).sum())
                rew += env.reward_manager._step_reward[m].sum(0)
                touched |= m & (env.scene[cs.GROUND_GROUP].touched.bool().view(N, -1).any(dim=1))
                g = robot.data.projected_gravity_b[m]
                tilts.append(torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))))
                gaps.append(torch.minimum((pw[m, 0] - pw[m, 1]).norm(dim=1), (pw[m, 2] - pw[m, 3]).norm(dim=1)))
                fz = wheels_sensor.data.force.view(N, -1, 3)[:, :, 2].abs()   # sensor order assumed FL, RL, FR, RR
                un = tw.aid_unload[:, list(LEG_OF_GEOM)] & m[:, None]        # [N, 4] in spacing order
                sup = (~tw.aid_unload[:, list(LEG_OF_GEOM)]) & m[:, None] & (tw.aid_dq.abs().amax(dim=1) > 0)[:, None]
                acc["f_un"] += float(fz[un].sum()); acc["n_un"] += float(un.sum())
                acc["f_sup"] += float(fz[sup].sum()); acc["n_sup"] += float(sup.sum())
                if prev is not None:
                    v = (pw - prev) / env.step_dt                                # world wheel-centre velocity
                    q = robot.data.root_link_quat_w[:, None, :].expand(N, 4, 4).reshape(-1, 4)
                    from mjlab.utils.lab_api.math import quat_apply_inverse
                    vb = quat_apply_inverse(q, v.reshape(-1, 3)).view(N, 4, 3)
                    ss = sup if lift > 0 or lateral else (m[:, None].expand(N, 4))
                    acc["slip"] += float(vb[..., 1].abs()[ss].sum()); acc["n_slip"] += float(ss.sum())
                # actual lift of unloading wheels relative to the base, vs commanded (mid-swing only)
                if lift > 0:
                    rel = pw - robot.data.root_link_pos_w[:, None, :]
                    q = robot.data.root_link_quat_w[:, None, :].expand(N, 4, 4).reshape(-1, 4)
                    from mjlab.utils.lab_api.math import quat_apply_inverse
                    zb = quat_apply_inverse(q, rel.reshape(-1, 3)).view(N, 4, 3)[..., 2]
                    acc["dz_err"] += float((zb[un] + 0.3545).sum()); acc["dz_n"] += float(un.sum())
            prev = pw.clone()
    n = max(acc["n"], 1.0)
    tilt = torch.cat(tilts) if tilts else torch.zeros(1, device=dev)
    gap = torch.cat(gaps) if gaps else torch.zeros(1, device=dev)
    drift = float((robot.data.root_link_pos_w[flat, :2] - start_xy[flat]).norm(dim=1).mean())
    return {"att": acc["wz"] / n / w, "R": float(rew.sum()) / n, "fall": acc["fall"], "rc": acc["rc"],
            "touch": float(touched[flat].float().mean()), "tilt95": float(torch.quantile(tilt[:200000], 0.95)),
            "gmin": 1000 * float(gap.min()), "gp1": 1000 * float(torch.quantile(gap[:200000], 0.01)),
            "f_un": acc["f_un"] / max(acc["n_un"], 1), "f_sup": acc["f_sup"] / max(acc["n_sup"], 1),
            "slip": acc["slip"] / max(acc["n_slip"], 1), "lift_mm": 1000 * acc["dz_err"] / max(acc["dz_n"], 1),
            "drift": drift}


# zero command: the aid must be exactly zero
env._cs_aid_cfg.update(lift=0.025, lateral=True, fixed=1.0)
env.reset()
tw.is_aid_ep[:] = True
tw.stand_until[:] = 0.0
with torch.no_grad():
    for _ in range(30):
        tw.request[:] = 0.0
        env.step(torch.zeros(N, env.action_manager.total_action_dim, device=dev))
print("zero command: max |aid dq| =", float(tw.aid_dq.abs().max()))
for mode in ("policy", "legs0"):
    print(f"\n==== mode {mode}")
    base = {}
    for label, lift, lat in CONFIGS:
        rows = []
        for w in CMDS:
            r = run(w, lift, lat, mode)
            if label == "baseline":
                base[w] = r["R"]
            rows.append(r)
            print(f"{label:12s} w {w:+.1f}: yaw {100 * r['att']:5.1f} %  R {r['R']:+.2f} (vs unassisted {r['R'] - base[w]:+.2f})"
                  f"  falls {r['fall']:.0f} rc {r['rc']:.0f} leg-touch {100 * r['touch']:.1f} %  tilt95 {r['tilt95']:.1f}"
                  f"  gap min/p1 {r['gmin']:.0f}/{r['gp1']:.0f}  Fz unload/support {r['f_un']:.0f}/{r['f_sup']:.0f} N"
                  f"  slip {r['slip']:.3f}  lift {r['lift_mm']:+.1f} mm  drift {r['drift']:.2f} m", flush=True)
env.close()
