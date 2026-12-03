# 222 — Slope climbing turns off-course on steep inclines: plan the fix (independent plan first)

Write `222_codex_plan.md`. Planning only, no code edits or launches. Claude writes `222_claude_plan.md` in parallel;
we then converge (223) and the team lead decides.

## Facts (all evaluator: MuJoCo CPU, measured leg curve, flipped braking, sensor noise 1; incline = gravity tilted
along world +x, 10 s from standing; uphill speed = world +x speed over 5-9 s after command onset)
- Parent m17a @4415 climbs on wheels only: 15 deg 2.26 m/s, 25 deg 1.53 m/s uphill at command 7, heading within
  +-4 deg on 25 deg (within +-15 deg on 15 deg). Real flat ground: heading change 1-2.5 deg in 10 s for m17a and m18s.
- Rule A (teacher, `collab/slopes_m17/vbias.py`): the actor's own forward speed estimate + b x gate, gate = incline
  ramp (sin 0.10 -> 0.24) x command ramp (3 -> 4 m/s), b 3.5, wheel target clamp 41 inside the gate. It switches the
  striding gait on uphill. Student m18s (`m16p/train/stages/m18s.env`, task option XT_D2_SLOPE 0.12: inverted-pyramid
  column, climbing commands 3-7 m/s on its cohort rows, teacher = A on every row, 310 updates from m17a).
- Uphill speed at command 7, fresh seeds 6-8 (m17a / A / m18s @4500 / m18s @4700):
  - with the evaluator's heading hold: 15 deg 2.26 / 4.03 / 3.71 / 3.77; 25 deg 1.53 / 1.91 / 2.27 / 2.33
  - without hold: 15 deg 2.25 / 3.91 / 3.35 / 3.52 (drift 11 / 24 / 42 / 38 deg); 25 deg 1.53 / 1.16 / -1.10 / -0.85
    (drift 2 / 80 / 136 / 134 deg)
  - 25 deg worst clearance (calf-trunk) 97 / 50 / 30 / 36 mm (floor 38). 11 deg with hold: 2.90 / 4.41 / 4.35 / 4.38.
- Time course, m18s @4724, 25 deg, command 7, no hold (seed 0): heading 0 -> 3 -> 11 -> 24 -> 69 -> 113 deg at
  t = 3, 4, 5, 6, 8, 10 s; measured yaw rate 0.08 -> 0.43 rad/s with yaw command 0; sideways speed 0.01 -> 0.88 m/s;
  roll 0.4 -> 9.6 deg; right wheels ~1 rad/s faster than left throughout the turn (the wheels sustain the turn).
  m17a in the same test: yaw rate ~0, wheels equal, roll < 1 deg.
- Training exposure: slope column 12-13 % of envs; the terrain curriculum slid the slope rows' mean level 10.0 -> 7.8
  (~12 deg) over the run; the d2 cohort climbing share ~4-5 % of resets. Labels on every row (E_FLAT 0), lambda 1000.
- Known: small yaw commands at speed are under-tracked by m17a (0.2 -> 0.1 rad/s at 5-7 m/s). The policy is blind:
  no heading observation, only yaw rate, projected gravity, joint states, command, own estimates.
- xTerra's slope test: unknown whether a driver holds heading (their 30 Nov report gives "vx +7 on 15 / 25 deg"
  peaks only). Team rules: no gain changes, torque <= 95 %, wheel target <= ~41 rad/s, clearance >= 38 mm, posture.

## What I want
1. Your diagnosis of the mechanism (weathervane / lateral grip loss of the striding gait on a steep incline, policy
   out of distribution, the rule itself, or something else), and which measurement would confirm it cheaply.
2. Your fix plan, ranked, cheapest decisive step first. Candidates I can see (attack / extend): (a) a yaw-aware gate
   in the rule (fade the bias with measured yaw rate and lateral gravity), (b) a corrective yaw term in the teacher on
   slopes (wheel differential / hip against measured yaw rate), (c) training changes: hold slope levels steep, more
   climbing rows, yaw disturbances / heading-free climbing scored on uphill progress, (d) accept only up to ~15-20 deg.
3. Gates for the next candidate (teacher and student), stated as numbers, including the no-hold 25 deg case.
4. What to ask xTerra, if anything, and whether the plan should wait for it.
