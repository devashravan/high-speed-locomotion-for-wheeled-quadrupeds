import shutil, os
R = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs"
p = os.path.join(R, "m26_6050", "README.md")
s = open(p, encoding="utf-8").read()
old = s[s.index("## Status"):]
new = """## Status (12-seed evaluation finished 4 Dec 02:45, W 35 / 34 / 33)
| | m26 @6050 | m25 @5651 | g1 (m22 + wrapper) |
|---|---|---|---|
| peak, 0 ms | 6.54 / 6.45 / 6.38 | 6.52 / 6.44 / 6.35 | 6.53 / 6.46 / 6.37 |
| 100 m, 0 ms (s) | 17.33 / 17.55 / 17.81 | 17.42 / 17.75 / 18.21 | 17.30 / 17.48 / 17.71 |
| 100 m, 20 ms (s) | 18.03 / 18.24 / 18.46 | 18.18 / 18.46 / 18.86 | 18.03 / 18.21 / 18.41 |
| slope 15 / 25 deg up (m/s, W 34) | 2.88 / 1.64 | 1.99 / 1.12 | 3.06 / 1.64 |
| turn wz (W 34) | 0.49 | 0.48 | 0.41 |
| blocks 10 cm failures (of 36) | 10 (4 self-contacts) | 7 (2) | 12 (1) |
| flat dash failures | 1/36 (self-contact, W 35 seed 4, 0 ms) | 0 | 0 |
| min wheel gap, dash (mm) | 251-257 | 248-251 | 257-262 |
| wheel above W, dash | 16 / 18 / 21 % | 17 / 18 / 19 % | 16 / 16 / 17 % |

@5900 (dash only): same speed as @6050 within 0.02 m/s, no failures.
Still fails the team lead's motor rule (every joint >= 95 % of its limit for < 35 % of the whole dash).
"""
open(p, "w", encoding="utf-8", newline="\n").write(s.replace(old, new))
os.chdir(R)
shutil.make_archive("m26_6050", "zip", ".", "m26_6050")
txt = """
- 4 Dec ~03:45 m26 @6050 12-seed result (eval finished 02:45; my waiter grepped M26_EVAL_EXIT but the script prints
  M25_EVAL_EXIT): speed = g1 (peak 6.54/6.45/6.38, 100 m 17.33/17.55/17.81 vs g1 17.30/17.48/17.71), slopes back to g1
  level (15 deg 3.00/2.88/2.75 vs m25 2.09/1.99/1.91), turn 0.50/0.49/0.48 (g1 0.44/0.41/0.40), blocks fail 10/36
  (m25 7, g1 12) with 4 self-contacts (m25 2, g1 1), NEW flat-dash self-contact W35 s4 at 0 ms, wheel above W
  16/18/21 % (g1 16/16/17). Zip runs/m26_6050.zip.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
print("ok")
