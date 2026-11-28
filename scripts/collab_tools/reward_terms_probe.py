"""Which reward terms pay for running faster than commanded? (tracking defect / control drift, 24 Nov)

Rolls two policies in the same measured-law env (same seed, every flat robot holding one dash speed) and prints,
for robots at least 3 s into the command and the episode, the mean of every weighted reward term per second
(``reward_manager._step_reward``), policy B minus policy A, sorted by size, with the speeds they hold.

    python reward_terms_probe.py <own-fast root> <A_jit.pt> <B_jit.pt> <dash speed> [--base fast] [--payload]
"""
import argparse
import sys
import warnings

import torch

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("dash", type=float)
ap.add_argument("--base", default="fast")
ap.add_argument("--payload", action="store_true")
ap.add_argument("--envs", type=int, default=192)
ap.add_argument("--steps", type=int, default=450)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--window", type=float, nargs=2, default=None, metavar=("T0", "T1"),
                help="score the episode-time window [T0, T1) s after the reset instead of the steady state")
args = ap.parse_args()
sys.path.insert(0, args.root)
warnings.simplefilter("ignore")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _meas_env_cfg  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr  # noqa: E402

dev = "cuda:0" if torch.cuda.is_available() else "cpu"


def roll(jit_path):
    cfg = _meas_env_cfg(False, args.base)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.envs
    if args.base != "stab2":
        cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.events.pop("push_force", None)
    if not args.payload:
        inertia = cfg.events["base_inertia"]
        inertia.params = {**inertia.params, "zero_frac": 1.0,
                          **({"corner_frac": 0.0} if "corner_frac" in inertia.params else {})}
        for k in ("payload_full_cases", "payload_ps_uniform"):
            cfg.events.pop(k, None)
    cfg.commands["twist"].rel_dash_envs = 1.0
    cfg.commands["twist"].dash_range = (args.dash, args.dash)
    torch.manual_seed(args.seed)
    env = ManagerBasedRlEnv(cfg, device=dev)
    policy = torch.jit.load(jit_path, map_location=dev).eval()
    obs, _ = env.reset()
    names = list(env.reward_manager.active_terms)
    tot = torch.zeros(len(names), device=dev)
    n, vsum = 0, 0.0
    on_t = torch.zeros(env.num_envs, device=dev)
    for _ in range(args.steps):
        with torch.no_grad():
            act = policy(obs["actor"])
        obs, *_ = env.step(act)
        cmd = env.command_manager.get_command("twist")
        ok = (cmd[:, 0] >= args.dash - 0.05) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
        flat = gr.on_flat(env, "twist", "flat")
        ok = ok if flat is None else ok & flat
        on_t = torch.where(ok, on_t + env.step_dt, torch.zeros_like(on_t))
        ep_t = env.episode_length_buf.to(on_t.dtype) * env.step_dt
        if args.window is None:
            sel = (on_t >= 3.0) & (ep_t >= 3.0)
        else:                                      # the launch: time since the reset, while the dash is held
            sel = ok & (ep_t >= args.window[0]) & (ep_t < args.window[1]) & (on_t >= ep_t - 0.03)
        if bool(sel.any()):
            tot += env.reward_manager._step_reward[sel].sum(dim=0)
            vsum += float(gr.heading_speed(env)[sel].sum())
            n += int(sel.sum())
    env.close()
    return names, (tot / max(n, 1)).cpu(), vsum / max(n, 1), n


na, ra, va, ca = roll(args.a)
nb, rb, vb, cb = roll(args.b)
assert na == nb
print(("steady state" if args.window is None else f"episode time {args.window[0]:g}-{args.window[1]:g} s") + ": "
      f"dash command {args.dash} m/s, base {args.base}, payload {'env' if args.payload else 'none'}: "
      f"A holds {va:.2f} m/s ({ca} robot-steps), B holds {vb:.2f} m/s ({cb})")
print(f"sum of all terms per second: A {float(ra.sum()):+.3f}  B {float(rb.sum()):+.3f}  B - A {float((rb - ra).sum()):+.3f}")
order = torch.argsort((rb - ra).abs(), descending=True)
print(f"{'term':28s} {'A':>8s} {'B':>8s} {'B - A':>8s}")
for i in order.tolist():
    if abs(float(rb[i] - ra[i])) < 0.003:
        continue
    print(f"{na[i]:28s} {float(ra[i]):+8.3f} {float(rb[i]):+8.3f} {float(rb[i] - ra[i]):+8.3f}")
