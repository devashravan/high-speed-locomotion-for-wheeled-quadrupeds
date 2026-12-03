"""Objective 1, step 0: what does the ObjD2 play config contain (events, command term, terrain, obs size)?"""
import os, sys
pass
sys.path.insert(0, r"D:\inter iit\final-submission")
import torch
import mjlab.tasks  # noqa: F401
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg

TASK = "xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjD2"
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = 4
print("events:", {k: (v.func.__name__ if hasattr(v.func, "__name__") else type(v.func).__name__, v.mode) for k, v in cfg.events.items()})
print("commands:", {k: type(v).__name__ for k, v in cfg.commands.items()})
tw = cfg.commands["twist"]
print("twist ranges:", tw.ranges)
tg = cfg.scene.terrain
print("terrain type:", getattr(tg, "terrain_type", None), "generator:", None if tg.terrain_generator is None else list(tg.terrain_generator.sub_terrains))
print("sim timestep:", cfg.sim.mujoco.timestep, "decimation:", cfg.decimation, "episode_s:", cfg.episode_length_s)
env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode=None)
obs, _ = env.reset()
print({k: tuple(v.shape) for k, v in obs.items()})
print("action dim", env.action_manager.total_action_dim)
