"""Mars debug: why arm 16's launch buffers never see t < 3 s. Builds the Arm16 env (128 envs), zero actions, prints per step
for a few launch-cohort envs: episode time, distance from env.scene.env_origins and terrain.env_origins, pitch, posture."""
import os

os.environ.setdefault("A15_START_LAUNCH", "4")
os.environ.setdefault("A15_START_UNEVEN", "1")
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import phase4_arm16_env_cfg as a16

cfg = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm16")
cfg.scene.num_envs = 128
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
env.reset()
act = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
for step in range(400):
    env.step(act)
    launch = env._xt_a15_launch
    ids = launch.nonzero().flatten()[:3]
    if step % 25 == 0 or step < 3:
        if ids.numel() == 0:
            print(step, "no launch envs")
            continue
        t = env.episode_length_buf[ids].float() * env.step_dt
        pos = env.scene["robot"].data.root_link_pos_w[ids, :2]
        d_scene = (pos - env.scene.env_origins[ids, :2]).norm(dim=1)
        d_terr = (pos - env.scene.terrain.env_origins[ids, :2]).norm(dim=1)
        pitch = torch.rad2deg(a16._pitch(env)[ids])
        print(f"step {step:3d} n_launch {int(launch.sum()):3d} ids {ids.tolist()} t {t.tolist()} d_scene "
              f"{[round(x, 2) for x in d_scene.tolist()]} d_terr {[round(x, 2) for x in d_terr.tolist()]} "
              f"pitch {[round(x, 1) for x in pitch.tolist()]} peak3 {[round(x, 1) for x in torch.rad2deg(env._xt_a16_peak3[ids]).tolist()]} "
              f"t10 {env._xt_a16_t10[ids].tolist()} cmd {env.command_manager.get_term('twist')._dash_cmd[ids, 0].tolist()}")
