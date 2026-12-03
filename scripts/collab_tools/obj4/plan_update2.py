p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj4_sim2real_plan.md"
s = open(p, encoding="utf-8").read()
s += """
## Autopilot: sensitivity sweep on m20b and the fix (3 Dec ~17:10; `collab/obj4/sweep4_m20b_report.txt`)
One factor at a time, 12 seeds per cell (bars / step / mixed excluded). Failures out of 12:

| factor | dash | push | uneven 8 | blocks 10 | smallest wheel gap mm |
|---|---|---|---|---|---|
| nominal | 1 | 0 | 0 | 3 | 172 |
| delay redrawn every step 0-20 ms | 0 | 1 | 1 | 5 | 146 |
| **delay drifting 0-20 ms, held ~100 ms** | **10** | **9** | 0 | 4 | 149 |
| delay drifting, held ~500 ms | 3 | 3 | 2 | 8 | 129 |
| fixed 20 ms | 0 | 0 | 1 | 8 | 158 |
| stale sensors 20 ms / jittered | 0 / 1 | 0 / 0 | 3 / 1 | 9 / 7 | 142 / 132 |
| torque x0.8 / 0.9 / 1.1, kd x0.8 / 1.2, encoder bias x2 | 0 | 0 | 0 | 1-5 | 165-197 |
| kp x1.2 (m18v fails this battery case too; gains fixed by rule) | 12 | 12 | 0 | 1 | 197 |
(turn and braking: no failures except jitter 0-30 ms braking 2 and drifting-100 braking 1.)

Decisions: the failure of item 7 is the **drifting** delay (held ~100 ms), not per-step jitter. Torque, damping and
encoder errors break nothing, so they get no new randomisation (Xie / Tan / xTerra). Fix = m22: from m20b, drifting
delay on 35 % of training envs (0-20 ms, hold time 20-500 ms log-uniform, redrawn per env at reset), copy weight x0.1
on those rows so PPO decides there, everything else m20b's recipe (teacher = m20b + the objective-2 calf limit on flat
rows). Gate for m22 (vs m20b, same seeds): drifting-delay dash / push failures down to ~0, no new failures elsewhere,
paired dash speed at 0 / 20 ms on 36 seeds not lower, battery not worse.
"""
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
