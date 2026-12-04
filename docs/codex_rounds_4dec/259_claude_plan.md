# 259 — Claude's own plan for "gear 3" (written before reading Codex 259)

Basis: `reports/Fast gait options for DHAV Hy.md` + notes; `Gait_Optimization_Papers.md` (4 Dec reading round, DIAL gate
from Codex 240); own rig code in `analysis/speed_limit/` (rig.py, trotrig*.py, boundrig.py, bound_search.py, hold_gait.py,
hold_robust.py, gait_viewer.py).

Checked today: `analysis/speed_limit/simcore.py` Motors uses the OLD deploy.yaml linear law and a +-45 wheel clip; only
`vmax_math.py` got the W damping (patch_wheel_w.py). So every rig result so far (7.0-7.7 trot limit, 6.45-6.81 held trot,
failed bound) is on old physics. The rig must be brought to the evaluator's current physics before any gait search.

## Step 0 — audit (hours, laptop CPU, no GPU)
- m36b physics-rate logs (gait_audit.py): instant of the minimum same-side gap per stride, both axle positions relative
  to their hips, each leg's phase; how the gate measures the gap (3D centre distance or fore-aft); which velocity the
  W 33-35 damping acts on (wheel joint velocity relative to the calf, or absolute spin).
- Phase-observability probe: fit a small classifier on m36b rollouts that predicts stride phase from the policy's own
  6-frame observation; repeat on any rig gait later. Decides whether 6 frames can carry a new gait (literature has no answer).

## Step 1 — rig parity (1 day, laptop)
- Port the evaluator's current law into simcore Motors: measured leg curve, mirrored braking, W damping, delay 0 / 20 ms.
- Parity test: replay m36b's recorded 50 Hz targets open-loop on the rig scene for 0.4-0.8 s windows; pass = trunk speed
  RMS <= 0.10 m/s, pitch RMS <= 2 deg, same contact sequence (Codex 240 bar). Stop and fix before Step 2 if it fails.

## Step 2 — one parameterised 3D pattern rig ("gear3rig") seeded from m36b (1 day)
- Pattern: per-joint Fourier fit of m36b's sprint targets, plus knobs: same-side lag L (0.5 trot ... 0 pace), left-right
  relation (diagonal / lateral / in-phase pairs = bound), front hip-in, stance-sweep amplitude, duty, cadence (held near
  4.1 Hz; swing time is binding).
- Feedback: hold_gait.py's IMU gains + per-pair Raibert touchdown angle from (speed, pitch, pitch rate) + front-rear phase
  correction (De & Koditschek Eq. 9 type; Cheetah 2 timing stabiliser kappa 0.3) for the paired gaits.
- Gate: L = measured (~0.31) reproduces m36b's held mean 6.2 +- 0.1 for 10 s, 0 falls.

## Step 3 — CMA-ES sweeps on Mars CPU (1-2 days, <= 20 evaluator processes)
Score each family by: held mean and peak over 10 s at 0 and 20 ms delay, W 33 / 34 / 35; every joint's share at >= 95 %
(< 35 %); min same-side gap (>= 281 mm); self-contacts; flight share (<= ~20 %, team lead decides); pitch range
(trot <= +-2 deg; bound up to 10-20 deg p-p only with the team lead's OK).
- 3a splayed trot: front hip-in 0-0.5 rad x stance travel.
- 3b lag sweep: L in {0.5, 0.375, 0.25, 0.125, 0} with diagonal and lateral pairing.
- 3c low-flight bound / half-bound with the pitch controller, started on-cycle.
Stop rule: a family continues only if it beats m36b by >= 0.2 m/s held mean OR >= 0.2 m/s peak with mean not lower, all
gates met at both delays. If no family passes in 2 days, gear 3 is parked and the trot levers (speed-push steps 2-4) go on.

## Step 3d — DIAL-MPC only as a fallback pattern source (<= 2 days, Codex 240 gate)
Only if Step 3 finds the speed but no stable closed-loop pattern. Crocoddyl/Aligator, MJPC, OCS2, Horizon, TOWR: no role
in this plan (no rolling contact / physics parity cost; TO results on other robots are already read). Cheetah-Software
and IRRL repo: gait-table numbers only (done in the report).

## Step 4 — gear-3 teacher wrapper over m36b (1 day)
- Below the switch: m36b. Switch on when command > 6.4 AND true speed >= ~6.1 (privileged); event = front-pair
  touchdown; morph L / hip-in over 3-5 strides; reverse on command drop.
- Evaluator checks: transition falls / self-contacts / gap at the switch; zero setting reproduces m36b exactly.

## Step 5 — distil (m36 recipe, 300-600 updates from m36b @6997, Mars)
Command-gated rows (gear 3 only on flat unloaded straight sprint rows), copy weight fading with command speed, PPO term kept,
episodes reset into teacher states at random phases, matched m36b continuation control. Checks every 100 updates.

## Step 6 — promotion + qualification = speed-push plan steps 5 and 7 (36 seeds per cell, sentinel cells).

## Relation to the speed-push plan (steps 2-8)
Speed-push step 2 (four trot teachers) is cheap and uses the same evaluator; run it on Mars in parallel with Steps 0-2 here
(laptop). Whichever passes its gate first is distilled; the other continues.
