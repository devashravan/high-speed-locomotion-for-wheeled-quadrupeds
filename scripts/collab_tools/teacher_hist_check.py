"""Arm 20f exactness check: the teacher history EstimatorPPO builds from the actor's newest frames (TeacherHistory,
backfilled on reset) must equal mjlab's own 12-frame observation group on the same states. Observation noise is off in
both groups so the frames are identical. Rolls a policy in the Arm20f env (resets happen) and prints the max abs
difference per step range, the number of reset events seen, and the teacher action difference.
Usage: teacher_hist_check.py <policy jit> <teacher jit> [num_envs=512] [steps=300]"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.rl.estimator import TeacherHistory
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm20f_env_cfg import add_teacher_obs

pol_p, teach_p = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 512
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 300
cfg = add_teacher_obs(load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20f"))
for g in ("actor", "teacher"):
    cfg.observations[g].enable_corruption = False
cfg.scene.num_envs = n
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(pol_p, map_location="cuda:0").eval()
teacher = torch.jit.load(teach_p, map_location="cuda:0").eval()
dims = (3, 3, 3, 16, 16, 16, 3)
th = TeacherHistory(dims, 12)
obs, _ = env.reset()
reset = torch.ones(n, dtype=torch.bool, device=env.device)
worst, worst_act, resets = 0.0, 0.0, 0
with torch.no_grad():
    for i in range(steps):
        th.push(TeacherHistory.newest(obs["actor"], dims), reset)
        d = float((th.input() - obs["teacher"]).abs().max())
        da = float((teacher(th.input()) - teacher(obs["teacher"])).abs().max())
        worst, worst_act = max(worst, d), max(worst_act, da)
        if d > 0 and i < 400:
            bad = ((th.input() - obs["teacher"]).abs().max(dim=1).values > 0).nonzero().flatten()[:3].tolist()
            print(f"HIST step {i}: max diff {d:.3g} envs {bad}")
        obs, _, term, trunc, _ = env.step(pol(obs["actor"]))
        reset = (term | trunc).bool()
        resets += int(reset.sum())
print(f"HIST steps {steps} envs {n} resets {resets}: max |built - mjlab| {worst:.3g}, max |teacher action diff| {worst_act:.3g}")
env.close()
