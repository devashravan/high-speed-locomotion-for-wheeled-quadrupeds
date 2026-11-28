"""One-off: register Phase4-Arm21W1D in own-fast dhav1w/__init__.py (25 Nov). Idempotent."""
p = r"D:\inter iit\own-fast\xterra_loco\mjlab\tasks\velocity\config\dhav1w\__init__.py"
s = open(p, encoding="utf-8").read()
if "Arm21W1D" in s:
    print("already registered")
    raise SystemExit
s = s.replace("arm21t2b_env_cfg, arm21t2w1c_env_cfg,", "arm21t2b_env_cfg, arm21t2w1c_env_cfg, arm21t2w1d_env_cfg,", 1)
anchor = 'register_mjlab_task(\n    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21T2C",'
add = ('register_mjlab_task(\n    task_id="xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Arm21W1D",\n'
       '    env_cfg=arm21t2w1d_env_cfg(),\n    play_env_cfg=arm21t2w1d_env_cfg(play=True),\n'
       '    rl_cfg=arm21_runner_cfg("arm21w1d"),\n    runner_cls=Dhav1wVelocityRunner,\n)\n')
assert anchor in s and "arm21t2w1d_env_cfg," in s
s = s.replace(anchor, add + anchor, 1)
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
