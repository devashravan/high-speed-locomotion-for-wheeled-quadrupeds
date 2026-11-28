"""Obstacle-demotion diagnosis (ChatGPT Round 60): the policy at a fixed forward command on terrain rows 0 / 5 / 10 /
15 / 19 of each hazard tile kind, separately. Every robot is put on the given row of its own column, heading along the
column (+x), command (V, 0, 0), 12 s, policy deterministic. Per tile kind and row: achieved speed, falls, robot-robot
contacts, share of robots with leg-ground contact, same-side wheel gap p1 / min, leg action magnitude (are the legs
working?), wheel lift events (a wheel off the ground for >= 60 ms while moving).
Usage (Mars): cs_obstacle_rows.py <model_jit.pt> [speed=1.5] [num_envs=1536]"""
import importlib
import math
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
TEACHER = len(sys.argv) > 4 and sys.argv[4] == "teacher"      # a 6-frame policy (20d): fed the newest 6 frames
est = importlib.import_module("xterra_loco.mjlab.rl.estimator")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

V = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
N = int(sys.argv[3]) if len(sys.argv) > 3 else 1536
dev = "cuda:0"
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 23
cfg.scene.num_envs = N
cfg.commands["twist"].resampling_time_range = (1000.0, 1000.0)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device=dev)
pol = torch.jit.load(sys.argv[1], map_location=dev).eval()
tw = env.command_manager.get_term("twist")
robot = env.scene["robot"]
terrain = env.scene.terrain
names = list(cfg.scene.terrain.terrain_generator.sub_terrains.keys())
st = cs.cs_state(env)
for k in cs.CLASSES:
    st["exams"][k]["cap"] = max(V, 1.0)
st["peak"] = max(V, 1.0)
wheel_geoms = cs._wheel_ids(env)
sensor = env.scene["wheels_ground_contact"]
LEGS = [i for i in range(16) if i not in est.WHEEL_ACTION_COLS]
STEPS, SKIP = 600, 50


def run(row):
    terrain.terrain_levels[:] = row
    terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    obs, _ = env.reset()
    from mjlab.envs.mdp.events import reset_root_state_uniform
    reset_root_state_uniform(env, torch.arange(N, device=dev), {"x": (-8.0, -8.0), "y": (-1.0, 1.0), "yaw": (0.0, 0.0)},
                             {})                            # 8 m before the tile centre, heading +x along the column
    for a in ("hold", "is_standing_env", "is_heading_env", "is_free", "is_challenge", "is_step", "row_exam"):
        getattr(tw, a)[:] = False
    tw.is_dash_env[:] = True
    tw.stand_until[:] = 0.0
    types = terrain.terrain_types.long()
    out = {}
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    fell = torch.zeros(N, dtype=torch.bool, device=dev)
    rc = torch.zeros(N, dtype=torch.bool, device=dev)
    touch = torch.zeros(N, dtype=torch.bool, device=dev)
    vx = torch.zeros(N, device=dev)
    act_mag = torch.zeros(N, device=dev)
    nstep = torch.zeros(N, device=dev)
    air = torch.zeros(N, 4, device=dev)
    lifts = torch.zeros(N, device=dev)
    gaps = [[] for _ in names]
    with torch.no_grad():
        for k in range(STEPS):
            tw.request[:] = torch.tensor([V, 0.0, 0.0], device=dev)
            x = obs["actor"]
            if TEACHER:
                from cs_teacher import teacher_obs
                x = teacher_obs(x)
            a = pol(x)
            obs, *_ = env.step(a)
            hit = env.termination_manager.get_term("cs_self_contact") & alive
            f = env.termination_manager.terminated & alive & ~hit
            rc |= hit
            fell |= f
            alive &= ~(hit | f | env.termination_manager.time_outs)
            if k < SKIP:
                continue
            m = alive
            touch |= m & (tw.contact_steps > 0)                # latched by cs_probe before the reward clears it
            vx += torch.where(m, robot.data.root_link_lin_vel_b[:, 0], torch.zeros_like(vx))
            act_mag += torch.where(m, a[:, LEGS].abs().mean(dim=1), torch.zeros_like(vx))
            nstep += m.float()
            found = sensor.data.found.view(N, -1) > 0
            air = torch.where(~found & m[:, None], air + 1, torch.zeros_like(air))
            lifts += ((air == 3).float().sum(dim=1)) * m.float()          # 60 ms off the ground
            pw = robot.data.geom_pos_w[:, wheel_geoms]
            d = torch.minimum((pw[:, 0] - pw[:, 1]).norm(dim=1), (pw[:, 2] - pw[:, 3]).norm(dim=1))
            for c in range(len(names)):
                mm = m & (types == c)
                if mm.any():
                    gaps[c].append(d[mm])
    for c, nm in enumerate(names):
        mc = types == c
        if not mc.any():
            continue
        g = torch.cat(gaps[c]) if gaps[c] else torch.zeros(1, device=dev)
        out[nm] = {"n": int(mc.sum()), "vx": float((vx[mc] / nstep[mc].clamp_min(1)).mean()),
                   "fall": float(fell[mc].float().mean()), "rc": float(rc[mc].float().mean()),
                   "touch": float(touch[mc].float().mean()), "act": float((act_mag[mc] / nstep[mc].clamp_min(1)).mean()),
                   "lifts": float((lifts[mc] / (nstep[mc].clamp_min(1) * env.step_dt)).mean()),
                   "gp1": 1000 * float(torch.quantile(g[:200000], 0.01)), "gmin": 1000 * float(g.min())}
    return out


print(f"command {V} m/s, {N} robots, 12 s, policy {sys.argv[1].split('/')[-3]}/{sys.argv[1].split('/')[-1]}")
print(f"{'row':>3s} {'tile':15s} {'n':>4s} {'vx':>5s} {'fall':>6s} {'rr':>6s} {'legtch':>7s} {'|a|leg':>7s} {'lift/s':>7s} {'gap p1':>7s} {'min':>5s}")
for row in (0, 5, 10, 15, 19):
    res = run(row)
    h = 1000 * (cs.OBSTACLE_HEIGHT[0] + (cs.OBSTACLE_HEIGHT[1] - cs.OBSTACLE_HEIGHT[0]) * row / 19)
    for nm, r in res.items():
        print(f"{row:3d} {nm:15s} {r['n']:4d} {r['vx']:5.2f} {100 * r['fall']:5.1f}% {100 * r['rc']:5.1f}% {100 * r['touch']:6.1f}%"
              f" {r['act']:7.3f} {r['lifts']:7.2f} {r['gp1']:7.0f} {r['gmin']:5.0f}   (obstacle height ~{h:.0f} mm)", flush=True)
env.close()
