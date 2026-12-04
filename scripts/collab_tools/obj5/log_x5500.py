txt = """
- 4 Dec ~05:30 team lead's model_5500 (Desktop zip = raw rsl_rl checkpoint, iter 5500, our shapes, 5 terrain cols; not
  any of our runs). Exported into our m26 jit (parity method checked 0.0); needs mirror averaging (without: 3.4 m/s, no
  stride); our deploy.yaml assumed. Dash 3 seeds: W 34 / 30 / 28 / 26 = 6.55/17.27 s, 6.27/18.01, 6.13/18.41, 5.94/18.95
  (m26 @6000: 6.48/17.51, 6.08/19.24, 3.02/34.80 rolling, 2.91/35.95) -> no low-W cliff. Steady commands (2 seeds):
  cmd2 W33/W28 1.71/1.54, cmd3 2.53/2.17 (m26 2.03/2.17, 3.09/3.31) -> undershoots 15-28 %, worse at high damping.
  Physics-step logs W 34 0 ms: first lift 0.96-1.08 s (same as m26), 6 m/s at 4.18-4.44 s (m26 4.46-4.66); WHEEL torque
  >= 95 % of limit 90-91 % of the dash (m26 41-44 %, g1 45 %), any wheel > 35 rad/s 14-15 % (m26 10-11 %), > W 76-77 %;
  thigh 22 %, knee 35 % (m26 24 / 36); pitch peak +3.8-4.2; no failures.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")
