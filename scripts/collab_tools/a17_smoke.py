"""Mars smoke test for arm 17: loaded envs see zero command while standing, then their dash command; buffers fill.
Usage: a17_smoke.py <policy_jit.pt>"""
import os
import sys

os.environ.setdefault("A15_START_LAUNCH", "4")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm17")
cfg.scene.num_envs = 512
env = ManagerBasedRlEnv(cfg, device="cuda:0")
pol = torch.jit.load(sys.argv[1], map_location="cuda:0").eval()
obs, _ = env.reset()
twist = env.command_manager.get_term("twist")
with torch.no_grad():
    for k in range(260):
        obs, *_ = env.step(pol(obs["actor"]))
        if k in (5, 40, 60, 160, 259):
            loaded = env._xt_a15_launch | env._xt_a15_uneven
            ids = loaded.nonzero().flatten()[:4]
            t = env.episode_length_buf[ids].float() * env.step_dt
            print(f"step {k:3d} loaded {int(loaded.sum())} (launch {int(env._xt_a15_launch.sum())}) t {[round(x, 2) for x in t.tolist()]} "
                  f"stand {[round(x, 2) for x in env._xt_a17_stand[ids].tolist()]} cmd_vx {[round(x, 2) for x in twist.vel_command_b[ids, 0].tolist()]} "
                  f"dash {[round(x, 2) for x in twist._dash_cmd[ids, 0].tolist()]} wz {[round(x, 2) for x in twist.vel_command_b[ids, 2].tolist()]} "
                  f"vx {[round(x, 2) for x in env.scene['robot'].data.root_link_lin_vel_b[ids, 0].tolist()]}")
L = env._xt_a15_launch
print("stand |vx| mean", float((env._xt_a17_stand_vx[L] / env._xt_a17_stand_steps[L].clamp_min(1)).mean()),
      "stand |pitch| max mean", float(env._xt_a17_stand_pitch[L].mean()), "disp", float(env._xt_a17_stand_disp[L].mean()),
      "launch peak mean", float(env._xt_a17_launch_peak[L].mean()))
