"""CleanScratch-1: the actuator delay the training really uses, in milliseconds, against the judge's 10 / 20 / 30 ms.
Reads the resolved env config (not the asset file), builds a small env and reads the live delay buffers."""
import importlib
import inspect
import warnings

import torch

cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402

cfg = cs.clean_scratch_env_cfg(play=False)
cfg.scene.num_envs = 2048
cfg.scene.terrain.terrain_generator.num_rows = 3
print("physics step %.4f s, decimation %d, control step %.4f s" % (cfg.sim.mujoco.timestep, cfg.decimation,
                                                                   cfg.sim.mujoco.timestep * cfg.decimation))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
env.reset()
robot = env.scene["robot"]
for act in robot.actuators if isinstance(robot.actuators, (list, tuple)) else list(robot.actuators.values()):
    c = act.cfg
    names = getattr(c, "target_names_expr", None) or getattr(c, "joint_names_expr", None)
    fields = {k: getattr(c, k) for k in dir(c) if "delay" in k.lower() and not k.startswith("_")}
    print(type(act).__name__, names, fields)
    for attr in dir(act):
        if "delay" in attr.lower() or "lag" in attr.lower():
            v = getattr(act, attr, None)
            if hasattr(v, "__dict__") and not callable(v):
                for k2, v2 in vars(v).items():
                    if isinstance(v2, torch.Tensor) and v2.numel() and v2.dtype in (torch.long, torch.int32, torch.int64):
                        u, n = torch.unique(v2, return_counts=True)
                        print("   ", attr + "." + k2, "values", u.tolist(), "share", [round(float(x) / v2.numel(), 3) for x in n])
    src = inspect.getsource(type(act))
    for ln in src.splitlines():
        if "lag" in ln and ("step" in ln.lower() or "#" in ln or '"""' in ln):
            print("    src:", ln.strip()[:150])
env.close()
