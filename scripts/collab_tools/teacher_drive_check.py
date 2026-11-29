"""Arm 20f validation (ChatGPT round 25: "validate the teacher observation and action conversion against its existing
evaluator before collecting BC targets"). Builds the Arm20d training env plus the 12-frame "teacher" observation group and
lets a policy DRIVE it: mode teacher = teammate A's Robust3 on obs["teacher"], mode student = our policy on obs["actor"].
For unloaded fast flat sprints whose command onset happens during the rollout, prints the launch nose-dip peak (deg,
+ = nose down, first 2.5 s after onset), the time from onset to vx >= 3 / 4 m/s, and falls. Robust3's evaluator launch:
dip 5-7 deg, t4 1.2-1.4 s; 20d @370: dip 11-12 deg, t4 1.7-1.9 s.
Usage: teacher_drive_check.py <teacher jit> <student jit> [num_envs=2048] [steps=450]"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "3")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm20e_env_cfg as e
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_arm20f_env_cfg import add_teacher_obs

teacher_p, student_p = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
steps = int(sys.argv[4]) if len(sys.argv) > 4 else 450
for mode in ("teacher", "student"):
    torch.manual_seed(0)
    cfg = add_teacher_obs(load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20d"))
    cfg.scene.num_envs = n
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    pol = torch.jit.load(teacher_p if mode == "teacher" else student_p, map_location="cuda:0").eval()
    obs, _ = env.reset()
    if mode == "teacher":
        print(f"CHECK teacher obs dim {tuple(obs['teacher'].shape)} actor obs dim {tuple(obs['actor'].shape)}")
    dev = env.device
    prev_s = torch.full((n,), -99.0, device=dev)
    tracking = torch.zeros(n, dtype=torch.bool, device=dev)
    pmax = torch.full((n,), -90.0, device=dev)
    t3 = torch.full((n,), float("nan"), device=dev)
    t4 = torch.full((n,), float("nan"), device=dev)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    done_rows = []
    with torch.no_grad():
        for i in range(steps):
            act = pol(obs["teacher"] if mode == "teacher" else obs["actor"])
            obs, _, term, trunc, _ = env.step(act)
            s = e._since(env)
            cohort = e._fast_flat_unloaded(env)
            start = cohort & (prev_s < 0) & (s >= 0) & (s < 2 * env.step_dt)
            tracking |= start
            pmax[start] = -90.0; t3[start] = float("nan"); t4[start] = float("nan"); fell[start] = False
            vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
            live = tracking & (s >= 0) & (s < 2.5)
            pmax = torch.where(live, torch.maximum(pmax, torch.rad2deg(e._pitch(env))), pmax)
            t3 = torch.where(tracking & torch.isnan(t3) & (vx >= 3.0), s, t3)
            t4 = torch.where(tracking & torch.isnan(t4) & (vx >= 4.0), s, t4)
            ended = tracking & ((s >= 3.0) | term | trunc)
            fell |= tracking & term & (s < 3.0)
            for j in ended.nonzero().flatten().tolist():
                done_rows.append((float(pmax[j]), float(t3[j]), float(t4[j]), bool(fell[j])))
            tracking &= ~ended
            prev_s = torch.where(term | trunc, torch.full_like(s, -99.0), s)
    r = torch.tensor(done_rows) if done_rows else torch.zeros(0, 4)
    ok = r[:, 3] == 0 if len(r) else r
    nanmean = lambda x: float(x[~torch.isnan(x)].mean()) if (~torch.isnan(x)).any() else float("nan")
    print(f"CHECK {mode}: launches {len(r)}  falls {int(r[:, 3].sum()) if len(r) else 0}  "
          f"dip mean {nanmean(r[ok, 0]):.1f} p90 {float(r[ok, 0].quantile(0.9)) if ok.any() else float('nan'):.1f} deg  "
          f"t3 {nanmean(r[ok, 1]):.2f} s  t4 {nanmean(r[ok, 2]):.2f} s  (t4 reached {float((~torch.isnan(r[ok, 2])).float().mean()) if ok.any() else 0:.2f})")
    env.close()
    del env
