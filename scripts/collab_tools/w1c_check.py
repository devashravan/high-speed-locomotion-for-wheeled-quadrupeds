"""Mars import check for W1c (and that T2 still builds). Run with PYTHONPATH=~/claude_stab XT_STAGE=5."""
import xterra_loco.mjlab.tasks  # noqa: F401
from mjlab.tasks.registry import load_env_cfg

c = load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W1C")
print("w1c weight", c.rewards["a21_track_c"].weight, "| W1b term present:", "a21_overspeed_b" in c.rewards,
      "| cmd", type(c.commands["twist"]).__name__, "| twist_target:", "twist_target" in c.commands)
load_env_cfg("xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T2")
print("T2 still builds")
