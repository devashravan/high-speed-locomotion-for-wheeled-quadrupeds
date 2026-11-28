"""Objective B3b (27 Nov night): rough-ground latency at speed. b3a showed the contact termination on all tiles is not
enough: the training command is capped at 3.5 m/s on obstacles and 4.0 on random_rough (terrain_speed_caps), while the
evaluator commands the forward limit on uneven 6 cm / bars 10 cm (the robot runs 4.8-5.5 there).
arm21b3_env_cfg = arm21b1c_env_cfg with terrain_speed_caps from XT_B3_CAPS ("obstacles:5.5,random_rough:6.0"); use with
XT_B_TERM_ALL=1. Registers xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB3 (runner arm21b1c_runner_cfg).
Usage: patch_objb3.py <repo root containing xterra_loco/>"""
import os
import sys

root = sys.argv[1]
d = os.path.join(root, "xterra_loco", "mjlab", "tasks", "velocity", "config", "dhav1w")

ENV = '''

# ===================== Objective B3b (27 Nov night): rough-tile speed caps raised =====================
def arm21b3_env_cfg(play=False):
    cfg = arm21b1c_env_cfg(play)
    if play:
        return cfg
    caps = dict(getattr(cfg.commands["twist"], "terrain_speed_caps", {}) or {})
    for item in os.environ.get("XT_B3_CAPS", "obstacles:5.5,random_rough:6.0").split(","):
        k, v = item.split(":")
        caps[k] = float(v)
    cfg.commands["twist"].terrain_speed_caps = caps
    return cfg
'''

REG = '''

from .phase4_arm21s_env_cfg import arm21b3_env_cfg  # noqa: E402

register_mjlab_task(
    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-ObjB3",
    env_cfg=arm21b3_env_cfg(),
    play_env_cfg=arm21b3_env_cfg(play=True),
    rl_cfg=arm21b1c_runner_cfg(),
    runner_cls=Dhav1wVelocityRunner,
)
'''

for name, text, mark in (("phase4_arm21s_env_cfg.py", ENV, "def arm21b3_env_cfg"), ("__init__.py", REG, "Phase4-ObjB3\"")):
    p = os.path.join(d, name)
    s = open(p, encoding="utf-8", newline="").read()
    if mark in s:
        print("already patched:", name)
        continue
    eol = "\r\n" if "\r\n" in s else "\n"
    open(p, "w", encoding="utf-8", newline="").write(s.rstrip("\r\n") + eol + text.replace("\n", eol))
    print("patched:", name)
