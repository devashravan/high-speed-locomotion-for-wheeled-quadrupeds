"""Objective 1 baseline, training-simulator side (mjlab / MuJoCo-Warp, laptop GPU).
Plays fixed test rows with a TorchScript policy in the ObjD2 play config, made deterministic and matched to the
evaluator rows: flat plane, fixed reset pose, no sensor noise, no encoder bias, fixed latency (physics steps of 5 ms),
measured leg law with FLIPPED braking on every env, nominal pose command, 1 s settle at zero command, then 10 s at the
row's command. One env per row; the command is written into the command term every policy step.
Output: JSON with per-row metrics and the command the actor actually saw.
Usage: python mj_rows.py <policy_jit> <out.json> [--lag 0] [--rows "stand:0,0,0;vx1:1,0,0;..."]
"""
import argparse, json, os, sys
sys.path.insert(0, r"D:\inter iit\final-submission")
import numpy as np
import torch
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2"
ROWS = "stand:0,0,0;vx1:1,0,0;vx4:4,0,0;vx7:7,0,0;vxm1:-1,0,0;vy05:0,0.5,0;wz1:0,0,1"

ap = argparse.ArgumentParser()
ap.add_argument("policy"); ap.add_argument("out")
ap.add_argument("--lag", type=int, default=0, help="actuator delay in 5 ms physics steps (4 = 20 ms)")
ap.add_argument("--rows", default=ROWS)
ap.add_argument("--settle", type=float, default=1.0); ap.add_argument("--dur", type=float, default=10.0)
ap.add_argument("--dump-first", default="", help="save actor inputs / outputs of the first ticks to this .npz")
a = ap.parse_args()
rows = [(r.split(":")[0], [float(v) for v in r.split(":")[1].split(",")]) for r in a.rows.split(";")]
dev = "cuda:0"

cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = len(rows)
cfg.scene.terrain.terrain_type = "plane"
cfg.scene.terrain.terrain_generator = None
for k in ("encoder_bias", "randomize_terrain"):
    cfg.events.pop(k, None)
rb = cfg.events["reset_base"].params
rb["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
rb["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
rj = cfg.events["reset_robot_joints"].params
for k in list(rj):
    if "range" in k:
        rj[k] = (1.0, 1.0) if "scale" in k else (0.0, 0.0)
cfg.observations["actor"].enable_corruption = False
for act in cfg.scene.entities["robot"].articulation.actuators:
    if hasattr(act, "delay_min_lag"):
        act.delay_min_lag = a.lag
        act.delay_max_lag = a.lag
tw = cfg.commands["twist"]
tw.resampling_time_range = (1e9, 1e9)
# the reset draws a command and back-fills the history with it: make that draw zero (we settle at zero anyway)
tw.ranges.lin_vel_x = (0.0, 0.0); tw.ranges.lin_vel_y = (0.0, 0.0); tw.ranges.ang_vel_z = (0.0, 0.0)
for k in ("rel_standing_envs", "rel_heading_envs", "rel_forward_envs", "rel_world_envs"):
    if hasattr(tw, k):
        setattr(tw, k, 0.0)
bp = cfg.commands["base_pose"]
bp.rel_default_envs = 1.0
bp.resampling_time_range = (1e9, 1e9)
cfg.episode_length_s = 1e9

env = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode=None)
pol = torch.jit.load(a.policy, map_location=dev)
obs, _ = env.reset()
robot = env.scene["robot"]
from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator
nflip = 0
for act in robot.actuators:
    if isinstance(act, MeasuredLegActuator):
        act.brake_frac[:] = 0.0
        nflip += 1
cmd_term = env.command_manager.get_term("twist")
cmds = torch.tensor([r[1] for r in rows], device=dev, dtype=torch.float32)
dt = env.step_dt
n_settle, n_run = int(round(a.settle / dt)), int(round(a.dur / dt))
log = {k: [] for k in ("vx", "vy", "wz", "h", "pitch", "roll", "seen_cmd", "done")}
dump = {"obs": [], "act": []}
with torch.no_grad():
    for i in range(n_settle + n_run):
        c = torch.zeros_like(cmds) if i < n_settle else cmds
        cmd_term.vel_command_b[:] = c
        if hasattr(cmd_term, "vel_command_w"):
            cmd_term.vel_command_w[:] = c
        o = env.observation_manager.compute_group("actor") if i > 0 else obs["actor"]
        if i > 0:
            o = obs["actor"]
        act = pol(o)
        if a.dump_first and len(dump["obs"]) < 60:
            dump["obs"].append(o.cpu().numpy()); dump["act"].append(act.cpu().numpy())
        obs, _, term, trunc, _ = env.step(act)
        if i >= n_settle:
            d = robot.data
            log["vx"].append(d.root_link_lin_vel_b[:, 0].cpu().numpy())
            log["vy"].append(d.root_link_lin_vel_b[:, 1].cpu().numpy())
            log["wz"].append(d.root_link_ang_vel_b[:, 2].cpu().numpy())
            log["h"].append(d.root_link_pos_w[:, 2].cpu().numpy())
            g = d.projected_gravity_b
            log["pitch"].append(torch.asin(g[:, 0].clamp(-1, 1)).cpu().numpy())
            log["roll"].append(torch.asin(-g[:, 1].clamp(-1, 1)).cpu().numpy())
            log["seen_cmd"].append(obs["actor"][:, 15:18].cpu().numpy())      # newest frame of the command term
            log["done"].append((term | trunc).cpu().numpy())
L = {k: np.stack(v) for k, v in log.items()}
t = np.arange(n_run) * dt
out = {"policy": a.policy, "lag_steps": a.lag, "dt": dt, "n_flipped_actuators": nflip, "rows": {}}
for j, (nm, c) in enumerate(rows):
    ax = int(np.argmax(np.abs(c))) if any(c) else 0
    key = ("vx", "vy", "wz")[ax]
    sig = L[key][:, j]
    sgn = np.sign(c[ax]) if c[ax] != 0 else 1.0
    late = t >= 6.0
    first_done = int(np.argmax(L["done"][:, j])) if L["done"][:, j].any() else -1
    out["rows"][nm] = dict(cmd=c, axis=key, peak=float(sgn * np.max(sgn * sig)), late_mean=float(sig[late].mean()),
                           vx_late=float(L["vx"][late, j].mean()), vy_late=float(L["vy"][late, j].mean()),
                           wz_late=float(L["wz"][late, j].mean()), h_mean=float(L["h"][late, j].mean()),
                           pitch_deg=float(np.degrees(L["pitch"][late, j].mean())),
                           seen_cmd_last=[float(v) for v in L["seen_cmd"][-1, j]], terminated_at_s=(t[first_done] if first_done >= 0 else None))
json.dump(out, open(a.out, "w"), indent=1)
if a.dump_first:
    np.savez(a.dump_first, obs=np.stack(dump["obs"]), act=np.stack(dump["act"]))
for nm, r in out["rows"].items():
    print(f"{nm:6s} cmd {r['cmd']} peak {r['peak']:+.3f} late {r['late_mean']:+.3f} | vx {r['vx_late']:+.2f} vy {r['vy_late']:+.2f} "
          f"wz {r['wz_late']:+.2f} h {r['h_mean']:.3f} pitch {r['pitch_deg']:+.1f} seen {np.round(r['seen_cmd_last'], 2)} term {r['terminated_at_s']}")
print("flipped-braking actuators:", nflip, "lag steps:", a.lag)
