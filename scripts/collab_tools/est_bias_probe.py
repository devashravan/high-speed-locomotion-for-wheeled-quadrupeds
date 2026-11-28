"""Does the actor regulate on its own speed estimate? (Codex round 48, question 4)

Rebuilds the actor from the checkpoint (estimator + MLP + left/right mirror), checks it against the exported JIT
policy, then rolls it in the measured-law Fast env with every flat robot holding one dash speed and with a fixed
offset added to the estimator's forward-speed output for a third of the robots each (-d, 0, +d). If the loop is
closed, a robot that is told it runs d m/s faster than it does slows down by about d; if the gait is played open
loop, the three groups run at the same speed.

    python est_bias_probe.py <own-fast root> <model_N.pt> <model_N_jit.pt> <dash speed> [--offset 0.5]
"""
import argparse
import sys
import warnings

import torch

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("ckpt")
ap.add_argument("jit")
ap.add_argument("dash", type=float)
ap.add_argument("--offset", type=float, default=0.5)
ap.add_argument("--envs", type=int, default=192)
ap.add_argument("--steps", type=int, default=450)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
sys.path.insert(0, a.root)
warnings.simplefilter("ignore")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from xterra_loco.mjlab.rl.estimator import _gather, actor_layout, mirror_maps  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _meas_env_cfg  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr  # noqa: E402

cfg = _meas_env_cfg(False, "fast")
cfg.seed = a.seed
cfg.scene.num_envs = a.envs
cfg.scene.terrain.terrain_generator.num_rows = 2
cfg.events.pop("push_force", None)
inertia = cfg.events["base_inertia"]
inertia.params = {**inertia.params, "zero_frac": 1.0, **({"corner_frac": 0.0} if "corner_frac" in inertia.params else {})}
for k in ("payload_full_cases", "payload_ps_uniform"):
    cfg.events.pop(k, None)
cfg.commands["twist"].rel_dash_envs = 1.0
cfg.commands["twist"].dash_range = (a.dash, a.dash)
torch.manual_seed(a.seed)
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
env = ManagerBasedRlEnv(cfg, device=dev)
jit = torch.jit.load(a.jit, map_location=dev).eval()
sd = torch.load(a.ckpt, map_location=dev, weights_only=False)["actor_state_dict"]


def mlp(prefix):
    keys = sorted({int(k.split(".")[1]) for k in sd if k.startswith(prefix + ".")})
    layers = []
    for i, k in enumerate(keys):
        w = sd[f"{prefix}.{k}.weight"]
        layers.append(torch.nn.Linear(w.shape[1], w.shape[0]))
        if i < len(keys) - 1:
            layers.append(torch.nn.ELU())
    net = torch.nn.Sequential(*layers).to(dev)
    net.load_state_dict({kk.split(prefix + ".")[1]: v for kk, v in sd.items() if kk.startswith(prefix + ".")})
    return net.eval()


est, actor = mlp("estimator"), mlp("mlp")
obs, _ = env.reset()
dim = obs["actor"].shape[-1]
slices, _cmd = actor_layout(dim)
oi, os_, ai, as_ = (t.to(dev) for t in mirror_maps(dim))


def act(x, d):
    """Deterministic action with ``d`` [N] m/s added to the estimated forward speed (both mirror branches)."""
    def mean(o):
        v = est(_gather(o, slices)).clone()
        v[:, 0] = v[:, 0] + d
        return actor(torch.cat((o, v), dim=-1))
    x_m = x.index_select(-1, oi) * os_
    return 0.5 * (mean(x) + mean(x_m).index_select(-1, ai) * as_)


with torch.no_grad():
    zero = torch.zeros(env.num_envs, device=dev)
    diff = float((act(obs["actor"], zero) - jit(obs["actor"])).abs().max())
print(f"rebuilt actor vs exported JIT on the reset observation: max |difference| {diff:.2e}")
assert diff < 1e-3, "the rebuilt actor is not the exported policy"
group = torch.arange(env.num_envs, device=dev) % 3
d = (group.float() - 1.0) * a.offset                         # -offset, 0, +offset
robot = env.scene["robot"]
on_t = torch.zeros(env.num_envs, device=dev)
rows, sens = [], []
for step in range(a.steps):
    with torch.no_grad():
        x = obs["actor"]
        action = act(x, d)
        if step % 10 == 0:                                   # how much an offset moves the action at these states
            sens.append((act(x, zero + a.offset) - act(x, zero - a.offset)).abs().mean(dim=0))
    cmd = env.command_manager.get_command("twist")
    ok = (cmd[:, 0] >= a.dash - 0.05) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    flat = gr.on_flat(env, "twist", "flat")
    ok = ok if flat is None else ok & flat
    on_t = torch.where(ok, on_t + env.step_dt, torch.zeros_like(on_t))
    # 3 s on the command AND 3 s into the episode: a reset that redraws the same dash keeps the command
    # but starts from standing (Codex round 49)
    sel = (on_t >= 3.0) & (env.episode_length_buf.to(on_t.dtype) * env.step_dt >= 3.0)
    if bool(sel.any()):
        rows.append(torch.stack((gr.heading_speed(env)[sel], group[sel].float()), dim=1))
    obs, *_ = env.step(action)
R = torch.cat(rows).cpu()
print(f"dash command {a.dash} m/s, unloaded, at least 3 s into the command; offset added to the estimated speed:")
for g, name in ((0, f"-{a.offset}"), (1, " 0.0"), (2, f"+{a.offset}")):
    m = R[:, 1] == g
    if bool(m.any()):
        print(f"  estimate {name} m/s: n {int(m.sum()):6d}  true speed mean {float(R[m, 0].mean()):.2f}  median {float(R[m, 0].median()):.2f}")
s = torch.stack(sens).mean(dim=0).cpu()
std = sd["distribution.std_param"].detach().cpu()
print(f"mean |action(+{a.offset}) - action(-{a.offset})| per action dim: {[round(float(v), 3) for v in s]}")
print(f"  mean over dims {float(s.mean()):.3f}; the policy's own action noise (std_param, as stored) mean {float(std.abs().mean()):.3f}")
env.close()
