"""Plan 35 check: on the r9t training env (noise on, as in training), how often does a sprint teacher differ from the
anchor on the rows R4BCPPO teaches (flat-or-not, straight, all six history commands > XT_R4_CX)? Rolls a policy and
reports the share of those rows where max |teacher - anchor| > 0.01, the mean difference, and the true vx there.
Usage: teach_gate_probe.py <policy jit> <teacher jit> <anchor jit> [num_envs=1024] [steps=1500]"""
import sys

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.rl.estimator import ONE_STEP_WIDTH

pol_p, t_p, a_p = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R9t")
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol, tea, anc = (torch.jit.load(p, map_location="cuda:0").eval() for p in (pol_p, t_p, a_p))
obs, _ = env.reset()
rows = on = 0
dsum, vx_on, vx_all = 0.0, [], []
robot = env.scene["robot"]
with torch.no_grad():
    for i in range(steps):
        a = obs["actor"]
        h = a.shape[-1] // ONE_STEP_WIDTH
        idx = torch.arange(h, device=a.device) * 3
        cx, cy, cw = a[:, idx], a[:, idx + 1], a[:, idx + 2]
        sel = (cy.abs().amax(1) < 0.05) & (cw.abs().amax(1) < 0.1) & (cx.amin(1) > 6.49)
        if i > 200 and bool(sel.any()):
            d = (tea(a[sel]) - anc(a[sel])).abs().amax(1)
            vx = robot.data.root_link_lin_vel_b[sel, 0]
            rows += int(sel.sum()); on += int((d > 0.01).sum()); dsum += float(d.sum())
            vx_all.append(vx); vx_on.append(vx[d > 0.01])
        obs, _, _, _, _ = env.step(pol(a))
va, vo = torch.cat(vx_all), torch.cat(vx_on)
q = torch.quantile(va, torch.tensor([0.1, 0.5, 0.9], device=va.device)).tolist()
print(f"rows {rows}: teacher != anchor on {on / max(rows, 1):.3f} (mean max|diff| {dsum / max(rows, 1):.4f}); "
      f"true vx on rows p10/50/90 {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}; vx where active "
      f"{float(vo.mean()) if vo.numel() else float('nan'):.2f}")
env.close()
