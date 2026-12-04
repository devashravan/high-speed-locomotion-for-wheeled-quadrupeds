# 241 — Define the "wheel-release gate" you named in 239 D

Write `241_codex_reply.md`: short. Read-only, no code edits outside `collab\`, no launches.

In 239 section D (first experiment, success criteria) you wrote: "no loss of gap, posture, signed torque or wheel-release
gates". The term "wheel-release gate" is not defined anywhere in our material. The step-1 plan
(`C:\Users\acer\Desktop\Obj5_Gait_Plan\step1_retraction_test.md`, read the success-criteria and assumption sections)
currently proposes: "time the wheel torque request spends near its limit is no worse than g1's", marked as an
assumption. Your 239 section C (Paper 3) also says "require wheel utilisation to release between high-load phases" and
"track per-wheel dwell and longest bursts near 95 %, and preserve the >= 98.5 % metric to compare with the parent's
~42 ms reference" (the team's earlier rule: worst wheel's longest burst at >= 98.5 % of its limit, m14 reference 42 ms).

Answer exactly:
1. What you meant by the wheel-release gate: the quantity (per wheel? which threshold: 95 % / 98.5 % of the signed DC
   limit 14 (1 - w/45) at the observed wheel speed? request or applied torque? physics-step or 50 Hz?), the window
   (whole dash, sprint window, stance only?), and the pass rule relative to the parent g1 (e.g. longest burst <= g1's
   + X ms, dwell fraction <= g1's + Y %).
2. Whether "release between high-load phases" means the wheel torque must drop below some level between consecutive
   stances, and if so which level and how that is measured.
3. One line: is the step-1 plan's proposed definition acceptable, or replace it with yours.
Facts: wheel PD loop torque = 0.5 (target - w), clipped by 14 (1 - w/45) N m; new wheel W 33-35 (damping
(14(1-W/45)-0.2)/W); g1 runs the wheels at ~31-33 rad/s mean in the sprint with the request often at its limit
(g1 W 34 zero5 metric wheel_sat_frac about 0.75 at 0 ms with no cap; g1 has cap 0.95).
