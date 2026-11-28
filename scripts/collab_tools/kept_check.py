"""Check the clean own-fast-kept tree on Mars (run with PYTHONPATH=<kept tree>, XT_STAGE=5): the package imports from
THIS tree, every registered dhav1w task builds, and the W2A / Arm20g task configs load."""
import os

import xterra_loco
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

print("package from", os.path.dirname(xterra_loco.__file__))
tasks = [t for t in list_tasks() if "Dhav1w" in t]
print(len(tasks), "dhav1w tasks registered")
bad = []
for t in tasks:
    try:
        load_env_cfg(t)
        load_rl_cfg(t)
    except Exception as e:                                       # noqa: BLE001
        bad.append((t, repr(e)[:160]))
print("failed to build:", bad if bad else "none")
c = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A")
r = load_rl_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W2A")
print("W2A:", type(c.commands["twist"]).__name__, r.algorithm.class_name, "save", r.save_interval,
      "| Arm20g builds:", load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm20g") is not None)
print("Arm21 tasks:", [t.split("-")[-1] for t in tasks if "Arm21" in t])
