open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(
    "\n- 4 Dec ~00:30 objective 5 step 3 (teacher search): gsat.py v2 on m22 (shown wheel speed raised to ~37 only when the "
    "wheels are maxed out, not gaining and the command is far above rolling speed; held on by leg swing; wheel commands "
    "unchanged, cap 95 %). Probe, 3 seeds: g1 (37, r0 0.6, d0 2.0, a0 5, q0 0.20) dash at W 40/37/35/34/33/31 = "
    "6.87/6.69/6.52/6.45/6.37/6.21 (no cliff; folded f112 5.08 at 31); commands 3/4/5 at W34 = 3.04/4.17/4.64 (f112 "
    "2.62/3.56/4.68). v1 (wheel target shifted by the same offset) ran away (wheels 14-25 rad/s). Pure RL m24p final: "
    "4.67/4.15/3.44 at 35/34/33, 3.1-3.2 at 32/31. Team lead: run the full 12-seed check of g1.\n")
m = r"C:\Users\acer\.claude\projects\D--inter-iit-high-speed-locomotion-for-wheeled-quadrupeds\memory\wheel-limit-33-35.md"
open(m, "a", encoding="utf-8").write(
    "\n**4 Dec results:** pure-RL arm m24p did NOT learn to run (4.67/4.15/3.44 at W 35/34/33, 3.1-3.2 at 32/31). Teacher "
    "`collab/obj5/gsat.py` v2 (team lead's idea: raise the SHOWN wheel speed to ~37 only when wheels are maxed out + not "
    "gaining + command >2 m/s above rolling speed, held by leg swing; wheel commands unchanged; v1 that also lowered the "
    "wheel target ran away) on m22, 3 seeds: g1 = 6.87/6.69/6.52/6.45/6.37/6.21 at W 40/37/35/34/33/31 (no cliff), "
    "commands 3/4/5 = 3.04/4.17/4.64. Full 12-seed check of g1 launched (obj5/g1_full.sh).\n")
print("ok")
