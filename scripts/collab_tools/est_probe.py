"""Does the actor's velocity estimator know how fast the robot runs? (tracking defect, 24 Nov)

Rolls a policy in the measured-law Fast env with every flat robot dashing at one commanded speed and compares the
estimator's forward-speed output (rebuilt from the checkpoint's ``estimator.*`` weights, fed with the same actor
observation) with the true body-frame forward speed, for unloaded and loaded robots, after 3 s on the command.

    python est_probe.py <own-fast root> <model_N.pt> <model_N_jit.pt> <dash speed> [--base fast] [--envs 256]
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
ap.add_argument("--base", default="fast")
ap.add_argument("--envs", type=int, default=256)
ap.add_argument("--steps", type=int, default=450)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()
sys.path.insert(0, a.root)
warnings.simplefilter("ignore")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

from xterra_loco.mjlab.rl.estimator import _gather, actor_layout  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_gait_env_cfg import _meas_env_cfg  # noqa: E402
from xterra_loco.mjlab.tasks.velocity.mdp import gait_rewards as gr  # noqa: E402

cfg = _meas_env_cfg(False, a.base)
cfg.seed = a.seed
cfg.scene.num_envs = a.envs
if a.base != "stab2":
    cfg.scene.terrain.terrain_generator.num_rows = 2
cfg.events.pop("push_force", None)
cfg.commands["twist"].rel_dash_envs = 1.0
cfg.commands["twist"].dash_range = (a.dash, a.dash)
torch.manual_seed(a.seed)
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
env = ManagerBasedRlEnv(cfg, device=dev)
policy = torch.jit.load(a.jit, map_location=dev).eval()
sd = torch.load(a.ckpt, map_location=dev, weights_only=False)["actor_state_dict"]
est = torch.nn.Sequential(torch.nn.Linear(*reversed(sd["estimator.0.weight"].shape)), torch.nn.ELU(),
                          torch.nn.Linear(*reversed(sd["estimator.2.weight"].shape)), torch.nn.ELU(),
                          torch.nn.Linear(*reversed(sd["estimator.4.weight"].shape))).to(dev)
est.load_state_dict({k.split("estimator.")[1]: v for k, v in sd.items() if k.startswith("estimator.")})
obs, _ = env.reset()
slices, _cmd = actor_layout(obs["actor"].shape[-1])
robot = env.scene["robot"]
default_kg = float(env.sim.get_default_field("body_mass")[robot.indexing.body_ids].sum())
rows = []
on_t = torch.zeros(env.num_envs, device=dev)
for step in range(a.steps):
    with torch.no_grad():
        act = policy(obs["actor"])
        v_hat = est(_gather(obs["actor"], slices))
    cmd = env.command_manager.get_command("twist")
    straight = (cmd[:, 0] >= a.dash - 0.05) & (cmd[:, 1].abs() < 0.05) & (cmd[:, 2].abs() < 0.05)
    flat = gr.on_flat(env, "twist", "flat")
    ok = straight if flat is None else straight & flat
    on_t = torch.where(ok, on_t + env.step_dt, torch.zeros_like(on_t))
    # 3 s on the command AND 3 s into the episode: a reset that redraws the same dash keeps the command
    # but starts from standing (Codex round 49)
    sel = (on_t >= 3.0) & (env.episode_length_buf.to(on_t.dtype) * env.step_dt >= 3.0)
    if bool(sel.any()):
        v_true = robot.data.root_link_lin_vel_b[:, 0]
        heavy = (gr.robot_mass(env) - default_kg) > 0.5
        rows.append(torch.stack((v_true[sel], v_hat[sel, 0], heavy[sel].float(), cmd[sel, 0]), dim=1))
    obs, *_ = env.step(act)
R = torch.cat(rows).cpu()
print(f"dash command {a.dash} m/s, base {a.base}: {R.shape[0]} robot-steps at least 3 s into the command")
for name, m in (("unloaded", R[:, 2] < 0.5), ("loaded", R[:, 2] > 0.5)):
    if not bool(m.any()):
        print(f"  {name:9s} none")
        continue
    vt, vh = R[m, 0], R[m, 1]
    print(f"  {name:9s} n {int(m.sum()):6d}  true speed mean {float(vt.mean()):.2f} median {float(vt.median()):.2f} | "
          f"estimate mean {float(vh.mean()):.2f} median {float(vh.median()):.2f} | estimate - true: mean "
          f"{float((vh - vt).mean()):+.2f}, p10 {float(torch.quantile(vh - vt, .1)):+.2f}, p90 "
          f"{float(torch.quantile(vh - vt, .9)):+.2f} | true - command {float((vt - R[m, 3]).mean()):+.2f}, "
          f"estimate - command {float((vh - R[m, 3]).mean()):+.2f}")
env.close()
