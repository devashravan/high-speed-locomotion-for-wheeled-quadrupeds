"""One-off (26 Nov, ChatGPT Round 99 R3D0): register Phase4-Arm21R3D0 = Arm21S2 env (mostly flat, sprint cohort, no
standing lane) + R3SprintBCPPO runner. Idempotent."""
p = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w\__init__.py"
s = open(p, encoding="utf-8").read()
if "Arm21R3D0" in s:
    raise SystemExit("already registered")
s = s.rstrip("\n") + (
    "\n\nregister_mjlab_task(\n    task_id=\"xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21R3D0\",\n"
    "    env_cfg=arm21s2_env_cfg(),\n    play_env_cfg=arm21s2_env_cfg(play=True),\n"
    "    rl_cfg=arm21r3d_runner_cfg(),\n    runner_cls=Dhav1wVelocityRunner,\n)\n")
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
