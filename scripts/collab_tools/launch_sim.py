"""Training-simulator launch measurement (ChatGPT Round 76: training vs evaluator launch mismatch). Rolls a policy in a
training task with its own command sampling and records every natural stand-then-sprint launch on a flat tile, unloaded,
target >= 5.5 m/s, stand >= 0.2 s (the Arm21 launch mask) for its first 3 s: forward speed, nose-down pitch (deg, from
the gravity vector in the base frame), base height above the env origin, front vertical-load share (wheel contact sensor,
FL+FR over all), the commanded speed. Per launch: time to sustained 4 m/s (0.2 s), plateau time (2.8 <= vx <= 3.4),
max dip, front share mean over the plateau samples, max front share; then the mean trace every 0.1 s.
Usage: launch_sim.py <task suffix> <policy jit> [num_envs=2048] [steps=2000]"""
import sys

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm21_env_cfg as a21

task, pol_p = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
cfg = load_env_cfg(f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{task}")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
K = int(round(3.0 / env.step_dt))
buf = torch.full((n, K, 5), float("nan"), device=env.device)
done = []
robot = env.scene["robot"]
obs, _ = env.reset()
with torch.no_grad():
    for i in range(steps):
        obs, *_ = env.step(pol(obs["actor"]))
        t = env.episode_length_buf.float() * env.step_dt
        stand = getattr(env, "_xt_a20a_stand", torch.zeros(n, device=env.device))
        m = a21._launch_mask(env)
        k = ((t - stand) / env.step_dt).round().long()
        d = robot.data
        g = quat_apply_inverse(d.root_link_quat_w, torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(n, 3))
        pitch = torch.rad2deg(torch.asin(g[:, 0].clamp(-1, 1)))
        fz = env.scene["wheels_ground_contact"].data.force.view(n, -1, 3)[:, :, 2].abs()
        share = (fz[:, 0] + fz[:, 1]) / fz.sum(1).clamp_min(1e-3)
        h = d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
        cmd = env.command_manager.get_command("twist")[:, 0]
        rec = torch.stack((d.root_link_lin_vel_b[:, 0], pitch, h, share, cmd), 1)
        ids = torch.nonzero(m & (k >= 0) & (k < K)).squeeze(1)
        if ids.numel():
            buf[ids, k[ids]] = rec[ids]
        fin = torch.nonzero(m & (k == K - 1)).squeeze(1)
        for e in fin.tolist():
            tr = buf[e].clone()
            if torch.isfinite(tr).all():
                done.append(tr.cpu())
            buf[e] = float("nan")
        reset = env.episode_length_buf <= 1
        buf[reset] = float("nan")
print(f"complete launches recorded: {len(done)}")
if done:
    T = torch.stack(done)                                   # [L, K, 5]
    dt = env.step_dt
    vx, pitch, h, share = T[..., 0], T[..., 1], T[..., 2], T[..., 3]
    ok4 = vx >= 4.0
    n02 = int(round(0.2 / dt))
    t4 = []
    for r in ok4:
        run = torch.nn.functional.conv1d(r.float()[None, None], torch.ones(1, 1, n02)).squeeze() >= n02
        idx = torch.nonzero(run)
        t4.append(float(idx[0]) * dt if idx.numel() else float("nan"))
    t4 = torch.tensor(t4)
    pl = (vx >= 2.8) & (vx <= 3.4)
    plateau = pl.float().sum(1) * dt
    dip = pitch.max(1).values
    fs_pl = torch.tensor([float(share[i][pl[i]].mean()) if pl[i].any() else float("nan") for i in range(len(T))])
    q = lambda x: f"{float(x.nanmean()):.3f} (p10 {float(x.nanquantile(0.1)):.3f}, p90 {float(x.nanquantile(0.9)):.3f})"
    print(f"t4 {q(t4)}; no 4 m/s in 3 s: {int(torch.isnan(t4).sum())}")
    print(f"plateau 2.8-3.4 s {q(plateau)}")
    print(f"dip deg {q(dip)}")
    print(f"front share in plateau {q(fs_pl)}; max front share {q(share.max(1).values)}")
    print(f"command mean {float(T[..., 4].mean()):.2f}; stand height (first tick) {float(h[:, 0].mean()):.3f}, min height {q(h.min(1).values)}")
    print("mean trace (t s: vx, pitch deg, front share, height):")
    for j in range(0, K, 5):
        print(f"  {j * dt:4.2f}: {float(vx[:, j].mean()):5.2f} {float(pitch[:, j].mean()):6.1f} {float(share[:, j].mean()):5.2f} {float(h[:, j].mean()):.3f}")
env.close()
