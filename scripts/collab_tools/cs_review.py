"""CleanScratch review of one JIT checkpoint on the training env (ChatGPT's update-100 list): 2048 robots, the policy
acting deterministically (mean action), 30 s. Prints, per ground class of the tile under the robot (flat / rough /
obstacles) for moving robots: same-side wheel distance min / p1 / p5 / median, front and rear track, fore-aft left and
right; every robot-robot contact EVENT with the contact sensor that saw it, the command, the tile class and the phase
(launch < 3 s after onset, cruise, stop); dash speed vs command on flat; falls.
Usage (Mars): cs_review.py <model_jit.pt> [num_envs=2048] [steps=1500]"""
import importlib
import sys
import warnings
from collections import Counter

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 5
cfg.scene.num_envs = N
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
obs, _ = env.reset()
env.episode_length_buf[:] = torch.randint(0, 1000, (N,), device=env.device)
tw = env.command_manager.get_term("twist")
names = {cs.FLAT: "flat", cs.ROUGH: "rough", cs.OBSTACLES: "obstacles"}
gaps = {k: [] for k in names}
track = {k: [] for k in names}
fa = {k: [] for k in names}
events = Counter()
falls = 0
vx_sum = cmd_sum = n_dash = 0.0
with torch.no_grad():
    for k in range(STEPS):
        act = pol(obs["actor"])
        obs, _, term, trunc, _ = env.step(act)
        hit = env.termination_manager.get_term("cs_self_contact")
        if hit.any():
            for i in hit.nonzero().flatten().tolist():
                groups = [g for g in cs.ROBOT_GROUPS if bool(env.scene[g].touched.bool().view(N, -1)[i].any())]
                c = tw.last_cmd[i]
                phase = "stop" if float(c.abs().sum()) < 0.1 else ("launch" if float(tw.since_onset[i]) < 3.0 else "cruise")
                events[(",".join(groups) or "?", names.get(int(tw.raw_tile_class()[i]), "?"), phase,
                        "fast" if float(c[0]) > 0.5 else "slow")] += 1
        falls += int((env.termination_manager.terminated & ~hit).sum())
        if k < 75:
            continue
        loco = cs.locomoting(env) & (env.episode_length_buf > 50)
        cls = tw.raw_tile_class()
        pos, (f, t) = cs._spacing(env)
        d = torch.stack(((pos[:, 0] - pos[:, 1]).norm(dim=1), (pos[:, 2] - pos[:, 3]).norm(dim=1)), dim=1)
        for c in names:
            m = loco & (cls == c)
            if m.any():
                gaps[c].append(d[m].min(dim=1).values)
                track[c].append(t[m])
                fa[c].append(f[m])
        dash = tw.is_dash_env & (cls == cs.FLAT) & (tw.since_onset > 3.0) & ~tw.is_step
        n_dash += float(dash.sum())
        vx_sum += float(env.scene["robot"].data.root_link_lin_vel_b[dash, 0].sum())
        cmd_sum += float(tw.command[dash, 0].sum())
print(f"flat dash: vx {vx_sum / max(n_dash, 1):.3f} at command {cmd_sum / max(n_dash, 1):.3f}  "
      f"({100 * vx_sum / max(cmd_sum, 1e-6):.0f} %)")
print(f"falls (not self-contact) {falls}, robot-robot contact events {sum(events.values())}  over {N} robots x {STEPS} steps")
for (grp, tile, phase, spd), n in events.most_common():
    print(f"   {n:4d}  sensor {grp:28s} tile {tile:9s} phase {phase:6s} command {spd}")
print("ground     samples  same-side gap mm: min    p1    p5   median | track F / R mm | fore-aft L / R mm")
for c, nm in names.items():
    if not gaps[c]:
        continue
    g = torch.cat(gaps[c]) * 1000
    t = torch.cat(track[c]) * 1000
    f = torch.cat(fa[c]) * 1000
    q = torch.quantile(g[torch.randperm(len(g), device=g.device)[:200000]], torch.tensor([0.01, 0.05, 0.5], device=g.device))
    print(f"{nm:10s} {len(g):8d}  {float(g.min()):19.0f} {float(q[0]):5.0f} {float(q[1]):5.0f} {float(q[2]):7.0f} | "
          f"{float(t[:, 0].mean()):4.0f} / {float(t[:, 1].mean()):4.0f}    | {float(f[:, 0].mean()):4.0f} / {float(f[:, 1].mean()):4.0f}")
env.close()
