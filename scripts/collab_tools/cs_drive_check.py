"""CleanScratch-1 end-to-end check without a policy: a wheels-only controller (legs at the default pose, each wheel at
the commanded forward speed +- the yaw differential) drives the real env. Prints the mean of every reward term on
forward-commanded robots, the exam windows and caps as they move, the terrain rows and the gait statistics.
Usage: cs_drive_check.py [num_envs=2048] [steps=4000] [start_cap=1.0]"""
import importlib
import sys
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2048
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
CAP0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
GAIN = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0        # 0: wheels held still (stand at any command)
R, HALF_TRACK, SCALE = 0.086, 0.1976, 5.0

cfg = cs.clean_scratch_env_cfg(play=False)
cfg.seed = 7
cfg.scene.num_envs = N
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
st = cs.cs_state(env)
for k in cs.CLASSES:
    st["exams"][k]["cap"] = CAP0
env.reset()
env.episode_length_buf[:] = torch.randint(0, 1500, (N,), device=env.device)      # stagger the time-outs, as the runner does
tw = env.command_manager.get_term("twist")
names = list(env.reward_manager.active_terms)
weights = {n: env.reward_manager.get_term_cfg(n).weight for n in names}
acc = torch.zeros(len(names), device=env.device)
acc_stand = torch.zeros(len(names), device=env.device)
n_fwd = n_stand = 0.0
vx_sum = cmd_sum = 0.0
act = torch.zeros(N, env.action_manager.total_action_dim, device=env.device)
log = {}
for step in range(STEPS):
    cmd = tw.command
    left = GAIN * (cmd[:, 0] - cmd[:, 2] * HALF_TRACK) / R / SCALE
    right = GAIN * (cmd[:, 0] + cmd[:, 2] * HALF_TRACK) / R / SCALE
    act.zero_()
    act[:, 3], act[:, 11] = left, left                                               # FL, RL
    act[:, 7], act[:, 15] = right, right                                             # FR, RR
    env.step(act)
    for k, v in env.extras.get("log", {}).items():
        if k.startswith("Curriculum/") or "cs_" in k:
            log[k] = float(v)
    fwd = (tw.command[:, 0] > 0.5) & (tw.since_onset > 1.0)
    stand = cs.standing(env)
    r = env.reward_manager._step_reward                                               # [N, terms], weighted, per second
    acc += r[fwd].sum(0)
    acc_stand += r[stand].sum(0)
    n_fwd += float(fwd.sum())
    n_stand += float(stand.sum())
    vx_sum += float(env.scene["robot"].data.root_link_lin_vel_b[fwd, 0].sum())
    cmd_sum += float(tw.command[fwd, 0].sum())
    if (step + 1) % 500 == 0:
        ex = st["exams"]
        print(f"step {step + 1:5d} caps " + " ".join(f"{k[:5]}={ex[k]['cap']:.2f}" for k in cs.CLASSES)
              + " | flat window steps %.0f eps %.0f closed %d rel %.3f fall %.3f good %d" % (
                  ex["flat"]["cnt"], ex["flat"]["eps"], ex["flat"]["closed"], ex["flat"]["m"].get("rel", float("nan")),
                  ex["flat"]["m"].get("fall", float("nan")), ex["flat"]["good"])
              + " | rows mean %.2f max %d" % (float(env.scene.terrain.terrain_levels.float().mean()),
                                              int(env.scene.terrain.terrain_levels.max())), flush=True)
print("\nforward-commanded robots: mean vx %.3f, mean command %.3f (%d samples); standing samples %d"
      % (vx_sum / max(n_fwd, 1), cmd_sum / max(n_fwd, 1), n_fwd, n_stand))
print("%-30s %8s %12s %12s" % ("term (weighted, per second)", "weight", "forward", "standing"))
for i, n in enumerate(names):
    print("%-30s %8.3g %12.4f %12.4f" % (n, weights[n], float(acc[i]) / max(n_fwd, 1), float(acc_stand[i]) / max(n_stand, 1)))
print("%-30s %8s %12.4f %12.4f" % ("TOTAL", "", float(acc.sum()) / max(n_fwd, 1), float(acc_stand.sum()) / max(n_stand, 1)))
print("\nexams:", {k: {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()} for k, v in st["exams"].items()})
print("stage cap %.2f peak %.2f" % (cs.stage_cap(env), st["peak"]))
for k in sorted(log):
    print("  %-48s %.4f" % (k, log[k]))
print("twist == twist_target:", bool(torch.equal(tw.command, env.command_manager.get_command("twist_target"))))
env.close()
