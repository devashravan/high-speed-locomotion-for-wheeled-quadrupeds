"""Where does the training reward pay for the drift? (24 Nov)

Rolls two policies in the FULL measured-law training env (all terrains, the env's own command mix, payloads and
pushes, same seed) and compares the weighted reward per second, policy B minus policy A: overall, per terrain
column, and per bin of the forward command the policy sees, with the terms that differ most in each cell.

    python reward_full_probe.py <own-fast root> <A_jit.pt> <B_jit.pt> [--base fast] [--envs 384] [--steps 700]
"""
import argparse
import sys
import warnings

import torch

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--base", default="fast")
ap.add_argument("--envs", type=int, default=384)
ap.add_argument("--steps", type=int, default=700)
ap.add_argument("--skip", type=int, default=50)
ap.add_argument("--seed", type=int, default=11)
args = ap.parse_args()
sys.path.insert(0, args.root)
warnings.simplefilter("ignore")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _meas_env_cfg  # noqa: E402

dev = "cuda:0" if torch.cuda.is_available() else "cpu"
BINS = ((-9.0, 1.0, "cmd < 1"), (1.0, 3.25, "1-3.25"), (3.25, 4.5, "3.25-4.5"), (4.5, 5.4, "4.5-5.4"), (5.4, 9.0, ">= 5.4"))


def roll(jit_path):
    cfg = _meas_env_cfg(False, args.base)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.envs
    torch.manual_seed(args.seed)
    env = ManagerBasedRlEnv(cfg, device=dev)
    policy = torch.jit.load(jit_path, map_location=dev).eval()
    obs, _ = env.reset()
    names = list(env.reward_manager.active_terms)
    terr = list(env.cfg.scene.terrain.terrain_generator.sub_terrains)
    tw = env.command_manager.get_term("twist")
    nt, nb, nr = len(terr) + 1, len(BINS), len(names)          # last terrain slot: off the grid
    tot = torch.zeros(nt, nb, nr, device=dev)
    cnt = torch.zeros(nt, nb, device=dev)
    vsum = torch.zeros(nt, nb, device=dev)
    falls = 0
    for step in range(args.steps):
        with torch.no_grad():
            act = policy(obs["actor"])
        cmd = env.command_manager.get_command("twist")[:, 0].clone()   # the command this action answers
        col = tw.current_tiles()[1].clone()
        obs, *_ = env.step(act)
        if step < args.skip:
            continue
        r = env.reward_manager._step_reward
        v = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        ti = torch.where(col < 0, torch.full_like(col, nt - 1), col)
        for b, (lo, hi, _n) in enumerate(BINS):
            m = (cmd >= lo) & (cmd < hi)
            if not bool(m.any()):
                continue
            idx = ti[m]
            tot[:, b].index_add_(0, idx, r[m])
            cnt[:, b].index_add_(0, idx, torch.ones_like(idx, dtype=cnt.dtype))
            vsum[:, b].index_add_(0, idx, v[m])
        falls += int(env.termination_manager.get_term("fell_over").sum())
    env.close()
    return names, terr + ["off grid"], tot.cpu(), cnt.cpu(), vsum.cpu(), falls


na, terr, ta, ca, va, fa = roll(args.a)
nb_, _t, tb, cb, vb, fb = roll(args.b)
assert na == nb_
dt_note = f"{args.envs} robots x {args.steps - args.skip} steps, base {args.base}, seed {args.seed}"
ra, rb = ta.sum(dim=(0, 1)) / ca.sum(), tb.sum(dim=(0, 1)) / cb.sum()
print(f"FULL training env ({dt_note}); fell_over terminations: A {fa}, B {fb}")
print(f"ALL robot-steps: reward per second A {float(ra.sum()):+.3f}  B {float(rb.sum()):+.3f}  B - A {float((rb - ra).sum()):+.3f}")


def top(d, k=6):
    order = torch.argsort(d.abs(), descending=True)[:k]
    return "  ".join(f"{na[i]} {float(d[i]):+.3f}" for i in order.tolist() if abs(float(d[i])) >= 0.005)


print("   biggest terms: " + top(rb - ra, 10))
print(f"\n{'terrain':22s} {'command':9s} {'share':>6s} {'speed A':>8s} {'speed B':>8s} {'B - A /s':>9s} {'x share':>8s}   biggest terms")
share_tot = float(ca.sum())
for t, tname in enumerate(terr):
    for b, (_lo, _hi, bname) in enumerate(BINS):
        if ca[t, b] < 200 or cb[t, b] < 200:
            continue
        a_, b__ = ta[t, b] / ca[t, b], tb[t, b] / cb[t, b]
        d = b__ - a_
        sh = float(ca[t, b]) / share_tot
        print(f"{tname:22s} {bname:9s} {100 * sh:5.1f}% {float(va[t, b] / ca[t, b]):8.2f} {float(vb[t, b] / cb[t, b]):8.2f} "
              f"{float(d.sum()):+9.3f} {float(d.sum()) * sh:+8.4f}   {top(d, 4)}")
