p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj3_stance_cot_plan.md"
s = open(p, encoding="utf-8").read()
s += """
## Autopilot update after the one-knob probes (3 Dec ~13:10; `collab/obj3/probe1_m20_report.txt`, parent m20 @5033)
| probe | standing energy | 1 m/s per metre | 3 m/s per metre | side effects |
|---|---|---|---|---|
| hip centring kappa 0.5 / 1 | -2 % / -2 % | +2 / +5 % | -1 / 0 % | hips sag OUTWARD +5-9 deg at 1 m/s (target to 0 is not angle to 0) |
| hip tuck-in -0.05 rad | +6 % | +2 % | -1 % | |
| front -15 / +15 / +30 mm | -13 / +20 / +44 % | +2 / -1 / -2 % | -3 / +1 / +1 % (copper +17 / +1 / +5 %) | 1 m/s tracking 0.92-0.95 for + shifts |
| rear +30 / +60 mm | **-27 / -40 %** | -1 / 0 % | 0 / +1 % (copper -2 / **+37 %**) | 3 m/s tracking 2.84 / 2.66 vs 2.92; uneven 4 cm +0.6 / +1.7 s |
Dashes unchanged for every probe (operators are off at sprint commands); no falls or contacts.
**Decisions:** (1) hip operators are dropped: the measured hip angle is already within 1-3 deg of zero in straight
running, and pulling the target to 0 makes it worse; "hip at 0" is reported as already met within 3 deg. (2) The only
consistent energy gain is **rear wheels forward while standing / at near-zero command** (rear-thigh holding torque
-57 to -93 %); at cruise it is neutral or harmful. Objective 3 becomes a standing-posture rule.
(3) Next: grid over rear shift 20 / 40 / 60 mm x front 0 / -15 mm x gate (stand only, or up to 0.5 m/s), with standing
robustness cells (10 kg front / rear payload, 15 deg slope facing up / down, 150 N pushes), braking 7 -> 0 (the
rule switches on as the command drops), go-stop, 0.5 / 1 m/s tracking, dash identity. `collab/obj3/grid3.py`.
"""
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
