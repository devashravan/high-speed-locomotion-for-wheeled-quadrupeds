"""Mars: the loaded-launch dive in the TRAINING simulator vs the evaluator (ChatGPT round 10c question).
Rolls a policy export (jit) in the Arm16 env (launch cohort: full forward-high 10 kg, commands 50 % U(3, 4.5) / 25 % 5.0 /
25 % 6.0) from env.reset() (no random episode lengths), then prints the env's own launch statistics per command:
episodes, success (peak pitch <= 20 deg in the first 3 s and 10 m within 8 s without a fall), mean / max peak pitch first 3 s.
Usage: a16_replay.py <policy_jit.pt> [num_envs=512] [steps=500]"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "4")
os.environ.setdefault("A15_START_UNEVEN", "1")
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401

policy = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 512
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 500
cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16")
cfg.scene.num_envs = n
mode = os.environ.get("A16_REPLAY_MODE", "train")
if mode in ("nominal", "friction"):           # the evaluator's nominal wheel friction 0.8 instead of U(0.25, 1.5)
    cfg.events["foot_friction"].params["ranges"] = (0.8, 0.8)
if mode == "nominal":                          # and no motor derating / brake scatter / encoder bias / actor noise
    cfg.events["leg_motor_law"].params.update(derate_frac=0.0, brake_range=(1.0, 1.0))
    cfg.events.pop("encoder_bias")
    cfg.observations["actor"].enable_corruption = False
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(policy, map_location="cuda:0").eval()
obs, _ = env.reset()
settle = float(os.environ.get("A16_REPLAY_SETTLE", "0"))       # zero command for this long, then the step (like the evaluator)
twist = env.command_manager.get_term("twist")
launch = env._xt_a15_launch.clone()
target = twist._dash_cmd[:, 0].clone()
k_on = int(round(settle / env.step_dt))
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16_env_cfg as a16
peak_rel = torch.full((n,), -180.0, device=env.device)
pitch_on = torch.zeros(n, device=env.device)
vx_on = torch.zeros(n, device=env.device)
vx_stand = torch.zeros(n, device=env.device)
with torch.no_grad():
    for k in range(steps + k_on):
        if k < k_on:
            twist._dash_cmd[launch, 0] = 0.0
            twist.vel_command_b[launch, 0] = 0.0
        elif k == k_on:
            twist._dash_cmd[launch, 0] = target[launch]
            twist.vel_command_b[launch, 0] = target[launch]
        obs, *_ = env.step(pol(obs["actor"]))
        pitch = torch.rad2deg(a16._pitch(env))
        vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
        if k < k_on:
            vx_stand += vx.abs() / max(k_on, 1)
        if k == k_on:
            pitch_on, vx_on = pitch.clone(), vx.clone()
        if k_on <= k < k_on + int(round(3.0 / env.step_dt)):
            peak_rel = torch.maximum(peak_rel, pitch)
cmd = target
peak = peak_rel
t10 = env._xt_a16_t10
print(f"replay {os.path.basename(policy)}  mode {mode}  envs {n} x {steps} steps (training sim, Arm16 env, from t = 0)")
for tag, m in (("5.0", (cmd - 5.0).abs() < 1e-3), ("6.0", (cmd - 6.0).abs() < 1e-3), ("U(3,4.5)", cmd < 4.51)):
    sel = launch & m
    if not sel.any():
        print(f"  cmd {tag}: no launch envs")
        continue
    p3 = peak[sel].cpu().numpy()
    print(f"  cmd {tag}: launch envs {int(sel.sum())}  settle {settle:.2f} s: |vx| standing {float(vx_stand[sel].mean()):.2f}, "
          f"onset pitch {float(pitch_on[sel].mean()):+.1f} vx {float(vx_on[sel].mean()):+.2f};  peak pitch 3 s after onset mean "
          f"{p3.mean():.1f} p90 {np.percentile(p3, 90):.1f} max {p3.max():.1f} deg")
env.close()
