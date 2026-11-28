"""One-off (26 Nov): register Phase4-Arm21S2 in own-fast dhav1w/__init__.py. Idempotent."""
p = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w\__init__.py"
s = open(p, encoding="utf-8").read()
if "Arm21S2" in s:
    raise SystemExit("already registered")
old = "from .phase4_arm21s_env_cfg import arm21s1_env_cfg, arm21s1_runner_cfg  # noqa: E402"
assert old in s
s = s.replace(old, "from .phase4_arm21s_env_cfg import arm21s1_env_cfg, arm21s1_runner_cfg, arm21s2_env_cfg, "
                   "arm21s2_runner_cfg  # noqa: E402")
s = s.rstrip("\n") + (
    "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21S2\",\n"
    "    env_cfg=arm21s2_env_cfg(),\n    play_env_cfg=arm21s2_env_cfg(play=True),\n"
    "    rl_cfg=arm21s2_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
