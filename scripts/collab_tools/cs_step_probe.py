"""Single-wheel stepping probe (ChatGPT Round 59). Run with XT_CS_AID=1 XT_CS_AID_FIXED=1 XT_CS_AID_MODE=step.
Configurations: baseline (aid off) and lift 40 / 60 mm x body shift 20 / 35 mm; commands (0, +-0.8), (0.5, +-0.5),
(1.0, +-0.5); modes: frozen policy + aid, legs at zero action + aid + wheel feed-forward. 512 robots on the flat column,
8 s, first 1.5 s dropped. MECHANICAL gates first: lifted-wheel Fz below 5 N during mid-swing, contact-free time per
swing >= 80 ms; then yaw attainment, reward vs unassisted, falls, robot-robot contacts, leg-ground contact, tilt p95,
gap, drift. Usage (Mars): ... cs_step_probe.py <model_jit.pt> [num_envs=512]"""
import importlib
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
est = importlib.import_module("xterra_loco.mjlab.rl.estimator")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

assert cs.AID_ON
N = int(sys.argv[2]) if len(sys.argv) > 2 else 512
dev = "cuda:0"
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 19
cfg.scene.num_envs = N
cfg.scene.terrain.terrain_generator.num_rows = 3
cfg.commands["twist"].resampling_time_range = (1000.0, 1000.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device=dev)
pol = torch.jit.load(sys.argv[1], map_location=dev).eval()
tw = env.command_manager.get_term("twist")
robot = env.scene["robot"]
W, SIDE = list(est.WHEEL_ACTION_COLS), torch.tensor(est.WHEEL_SIDE, device=dev)
sensor = env.scene["wheels_ground_contact"]                    # wheels FL, FR, RL, RR = the aid's leg order
wheel_geoms = cs._wheel_ids(env)                               # spacing order FL, RL, FR, RR
CONFIGS = (("baseline", 0.0, 0.0), ("L40 S20", 0.04, 0.02), ("L40 S35", 0.04, 0.035), ("L60 S20", 0.06, 0.02),
           ("L60 S35", 0.06, 0.035))
CMDS = ((0.0, 0.8), (0.0, -0.8), (0.5, 0.5), (0.5, -0.5), (1.0, 0.5), (1.0, -0.5))
STEPS, SKIP = 400, 75
env._cs_aid_cfg.update(mode="step", max_x=1.05)


def run(vx, w, lift, shift, mode):
    on = lift > 0
    env._cs_aid_cfg.update(lift=lift, shift=shift, fixed=1.0 if on else 0.0)
    obs, _ = env.reset()
    for a in ("hold", "is_standing_env", "is_heading_env", "is_dash_env"):
        getattr(tw, a)[:] = False
    tw.stand_until[:] = 0.0
    tw.is_aid_ep[:] = True
    flat = env.scene.terrain.terrain_types == tw.flat_col
    c = torch.tensor([vx, 0.0, w], device=dev)
    acc = dict(n=0.0, wz=0.0, vx=0.0, fall=0.0, rc=0.0, mid=0.0, mid_low=0.0, fmin=1e9, air_steps=0.0, swings=0.0)
    touched = torch.zeros(N, dtype=torch.bool, device=dev)
    air_run = torch.zeros(N, 4, device=dev)
    was_swing = torch.zeros(N, 4, dtype=torch.bool, device=dev)
    tilts, gaps = [], []
    start = None
    act = torch.zeros(N, env.action_manager.total_action_dim, device=dev)
    rew = 0.0
    with torch.no_grad():
        for k in range(STEPS):
            tw.request[:] = c
            if mode == "policy":
                act = pol(obs["actor"])
            else:
                act.zero_()
                act[:, W] = (c[0] + SIDE * 0.1976 * c[2]) / 0.086 / 5.0
            obs, r, *_ = env.step(act)
            hit = env.termination_manager.get_term("cs_self_contact")
            fell = env.termination_manager.terminated & ~hit
            if k == SKIP:
                start = robot.data.root_link_pos_w[:, :2].clone()
            if k <= SKIP:
                continue
            m = flat & (env.episode_length_buf > SKIP)
            acc["n"] += float(m.sum())
            acc["wz"] += float(robot.data.root_link_ang_vel_b[m, 2].sum())
            acc["vx"] += float(robot.data.root_link_lin_vel_b[m, 0].sum())
            acc["fall"] += float((fell & flat).sum())
            acc["rc"] += float((hit & flat).sum())
            rew += float(env.reward_manager._step_reward[m].sum())
            touched |= m & env.scene[cs.GROUND_GROUP].touched.bool().view(N, -1).any(dim=1)
            g = robot.data.projected_gravity_b[m]
            tilts.append(torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))))
            pw = robot.data.geom_pos_w[:, wheel_geoms]
            gaps.append(torch.minimum((pw[m, 0] - pw[m, 1]).norm(dim=1), (pw[m, 2] - pw[m, 3]).norm(dim=1)))
            if on:
                fz = sensor.data.force.view(N, -1, 3)[:, :, 2].abs()
                found = sensor.data.found.view(N, -1) > 0
                sw = tw.aid_unload & m[:, None]                                   # [N, 4] wheel in its swing
                ph = torch.remainder(tw.aid_t + 0.8 * tw.aid_diag0.float(), 4 * cs.STEP_SLOT_S)
                # mid-swing: the middle 0.1 s of the 0.2 s swing (lift > ~half)
                mid = sw & (tw.aid_dq.abs().amax(dim=1) > 0)[:, None]
                acc["mid"] += float(mid.sum())
                acc["mid_low"] += float((fz[mid] < 5.0).sum())
                if mid.any():
                    acc["fmin"] = min(acc["fmin"], float(fz[mid].min()))
                air = sw & ~found
                air_run = torch.where(sw, air_run + air.float(), air_run)
                ended = was_swing & ~sw
                acc["air_steps"] += float(air_run[ended].sum())
                acc["swings"] += float(ended.sum())
                air_run = torch.where(ended, torch.zeros_like(air_run), air_run)
                was_swing = sw
    n = max(acc["n"], 1.0)
    tilt, gap = torch.cat(tilts), torch.cat(gaps)
    return {"att": acc["wz"] / n / w, "vx": acc["vx"] / n, "R": rew / n, "fall": acc["fall"], "rc": acc["rc"],
            "touch": float(touched[flat].float().mean()), "tilt95": float(torch.quantile(tilt[:200000], 0.95)),
            "gp1": 1000 * float(torch.quantile(gap[:200000], 0.01)), "gmin": 1000 * float(gap.min()),
            "low": acc["mid_low"] / max(acc["mid"], 1.0), "fmin": acc["fmin"] if acc["mid"] else float("nan"),
            "air_ms": 1000 * env.step_dt * acc["air_steps"] / max(acc["swings"], 1.0),
            "drift": float((robot.data.root_link_pos_w[flat, :2] - start[flat]).norm(dim=1).mean())}


for mode in ("legs0", "policy"):
    print(f"\n==== mode {mode}", flush=True)
    base = {}
    for label, lift, shift in CONFIGS:
        for vx, w in CMDS:
            r = run(vx, w, lift, shift, mode)
            if label == "baseline":
                base[(vx, w)] = r["R"]
            print(f"{label:9s} cmd ({vx:.1f}, {w:+.1f}): yaw {100 * r['att']:5.1f} %  vx {r['vx']:+.2f}  "
                  f"R {r['R']:+.2f} ({r['R'] - base[(vx, w)]:+.2f})  swing Fz<5N {100 * r['low']:4.0f} % min {r['fmin']:.1f} N"
                  f"  air/swing {r['air_ms']:4.0f} ms  falls {r['fall']:.0f} rc {r['rc']:.0f} legtouch {100 * r['touch']:.1f} %"
                  f"  tilt95 {r['tilt95']:.1f}  gap p1/min {r['gp1']:.0f}/{r['gmin']:.0f}  drift {r['drift']:.2f}", flush=True)
env.close()
