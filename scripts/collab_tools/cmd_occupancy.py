"""Training command occupancy (ChatGPT Round 73, before Branch T0): roll a policy in a training task with its own command
sampling and report, over env steps, the share of forward commands in bands (<0, 0-1, 1-3.25, 3.25-5.25, 5.25-6, >=6
m/s; |vy| and |wz| small or not), the share of SUSTAINED 3.25-5.25 commands (unchanged for >= 4 s), and the share of
sprint (stand-then-dash) envs. Usage: cmd_occupancy.py <task suffix> <policy jit> [num_envs=1024] [steps=1500]"""
import sys

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401

task, pol_p = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
cfg = load_env_cfg(f"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-{task}")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
tw = env.command_manager.get_term("twist")
obs, _ = env.reset()
bands = [(-99, 0), (0, 1), (1, 3.25), (3.25, 5.25), (5.25, 6.0), (6.0, 99)]
cnt = torch.zeros(len(bands))
cnt_straight = torch.zeros(len(bands))
same = torch.zeros(n, device=env.device)
prev = tw.command[:, 0].clone()
sus, sprint, tot = 0, 0, 0
hi_n, cmax, tmax = 0, 0.0, 0.0
anc_hi, anc_mid, mid_n = 0, 0, 0
with torch.no_grad():
    for i in range(steps):
        obs, *_ = env.step(pol(obs["actor"]))
        c = tw.command
        cx = c[:, 0]
        straight = (c[:, 1].abs() < 0.1) & (c[:, 2].abs() < 0.1)
        same = torch.where((cx - prev).abs() < 1e-4, same + env.step_dt, torch.zeros_like(same))
        prev = cx.clone()
        for j, (lo, hi) in enumerate(bands):
            b = (cx >= lo) & (cx < hi)
            cnt[j] += float(b.sum())
            cnt_straight[j] += float((b & straight).sum())
        sus += int(((cx >= 3.25) & (cx < 5.25) & (same >= 4.0)).sum())
        hi_n += int((cx >= 6.75).sum())
        am = env.extras.get("anchor_mask")
        if am is not None:
            anc_hi += int((am & (cx >= 6.75)).sum())
            mid = (cx >= 5.5) & (cx < 6.75)
            anc_mid += int((am & mid).sum())
            mid_n += int(mid.sum())
        cmax = max(cmax, float(cx.max()))
        tmax = max(tmax, float(tw.target_command[:, 0].max()))
        sp = getattr(tw, "is_sprint_env", None)
        if sp is not None:
            sprint += int(sp.sum())
        tot += n
print("COMMAND OCCUPANCY (share of env steps)")
for j, (lo, hi) in enumerate(bands):
    print(f"  vx in [{lo}, {hi}): {cnt[j] / tot:.3f}  (straight |vy|,|wz| < 0.1: {cnt_straight[j] / tot:.3f})")
print(f"  sustained >= 4 s in [3.25, 5.25): {sus / tot:.4f}")
print(f"  sprint envs: {sprint / tot:.3f}")
print(f"  cmd >= 6.75: {hi_n / tot:.4f}; max command {cmax:.2f}, max reward target {tmax:.2f}")
print(f"  sprint-anchor mask on: {anc_hi / max(hi_n, 1):.3f} of cmd >= 6.75 steps, {anc_mid / max(mid_n, 1):.3f} of 5.5-6.75 steps")
env.close()
