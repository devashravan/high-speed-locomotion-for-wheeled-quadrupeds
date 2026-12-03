# Objective 4 — sim-to-real robustness in simulation: final plan (Claude + Codex, rounds 228-229, 3 Dec)

Team lead's items: "1. sim2real (more important than sim2sim) and sim2sim papers implement." and "7. Self contact in
latency continuously fluctuating between 0 to 20 ms." Base: m18v @4724 now; qualification on the settled
objective 2 / 3 student. Rules that bind every step:
- **No speed may be traded**: dash peak, sustained speed and 100 m time, paired with the parent, at 0 ms, fixed
  20 ms and jitter; a reproducible loss vetoes acceptance; gains welcome.
- **Bars, steps and the mixed course count for nothing.** Obstacle cells are uneven 4 / 8 cm and blocks up to
  10 cm.
- **Too much domain randomisation hurts** (xTerra's remark; Xie et al. and Tan et al. measured it). The default is
  zero new randomisation, and existing over-wide ranges are candidates to narrow.
- No kp / kd / actuator changes in deploy.yaml; torque <= 95 % of the DC envelope; wheel target <= ~41 rad/s.

## Evidence so far (m18v, evaluator, noise seeds 0-5; `collab/obj4/lat_base.py`)
| cell | fixed 0 ms | fixed 20 ms | delay resampled every action, uniform 0-20 ms |
|---|---|---|---|
| 100 m dash, command 7 | 6.900 m/s, 16.53 s, closest pair calf-trunk ~40 mm | 6.373, 17.43 s, calf-trunk ~39 mm | 6.655, 17.13 s; **same-side front-rear wheels at 13.5 / 14.8 / 18.4 / 24.0 mm in 4 of 6 seeds** |
| 6 cm uneven, 5 m/s | 0 contacts | **2 of 6 self-contacts** | 0 contacts |
| turn (3, 0, 0.5) | wz 0.50 | 0.51 | 0.51 |
Training today holds **one fixed delay per episode** (0 / 10 / 20 / 30 ms), so the policy has never seen a delay
change inside a run. Jitter brings exactly the front-rear wheel pairs of item 7 close; no contact yet in 6 seeds.

## Literature (the bounded list that closes item 1)
| paper | what we take |
|---|---|
| Xie et al., "Dynamics Randomization Revisited", ICRA 2021 (arXiv 2011.02404) | randomisation neither necessary nor sufficient; it made the trot conservative (max 0.9 vs 1.1 m/s); latency-only randomisation (<= 20 ms) gave tolerance to 32 ms. Sensitivity first, randomise only what breaks |
| Tan et al., "Sim-to-Real: Learning Agile Locomotion for Quadruped Robots", RSS 2018 (arXiv 1804.10332) | measured motor model + latency; one-factor sweeps exposed a nominal-performance cost of randomisation. Use one-factor sweeps to pick ranges |
| Dai, Liu, Tang, "Robust Locomotion Control of Quadrupedal Wheel-Legged Robots via Contrastive History-Aware RL", Machines 2026 | blind wheel-legged robot; delay resampled every control tick, previous target held until the new one is due. Our first training change |
| Sandha et al., "Sim2Real Transfer for Deep RL with Stochastic State Transition Delays", CoRL 2020 | randomising varying delays is weaker than giving the policy the delay (Time-in-State: real car 20 / 17 / 13 vs 11 / 7 laps of 24 at 20 / 60 / 100 ms). **Not implementable** without a measured delay at inference (no hardware); we take its lesson instead: train on varying delay, not only fixed |
| Hwangbo et al., Science Robotics 2019 (actuator network) | **not possible** (needs logged hardware trajectories); our stand-in is the organiser's measured (dyno) leg curve with mirrored braking, already in the evaluator, plus the torque-scale sweep in step 2 |

## Steps
1. **Evaluator extensions** (a copy, never the official one): correlated action jitter (delay redrawn with
   probability 1 - exp(-20 ms / tau) per tick, tau 100 and 500 ms, held between draws); buffered proprioception delay
   (gyro, gravity, joints; fixed 10 / 20 ms and 0-20 ms jitter); timestamps of sensor sample, target issue and
   application; **wheel-to-wheel distance for the same-side pairs at every physics step** (the evaluator's "min
   clearance" picks any pair, e.g. calf-trunk).
2. **One-factor sensitivity sweep on m18v** (Xie / Tan), on the training machine, 12 fresh seeds per cell, cells =
   100 m dash, turns, braking 7 -> 0, 250 N push at top speed, uneven 4 / 8 cm, blocks 10 cm; factors one at a time:
   per-tick jitter 0-10 / 0-20 / 0-30 ms, correlated jitter, observation delay, leg torque x 0.8 / 0.9 / 1.1, kp / kd x
   0.8 / 1.2 (evaluator only), encoder bias x 2, friction endpoints. Output: which factor causes contacts, falls, near
   misses or speed loss, and at what level. Also replay the 6 cm uneven fixed-20 ms contacts to find their cause.
3. **Fix only what broke.** First and expected: **per-tick action jitter 0-20 ms in training** (Dai: resample each
   policy tick, hold the old target until the new one is due), mixed with the existing fixed episode delays and a
   clean sprint share. Torque scaling 0.9-1.0 by episode only if step 2 finds a failure in that range. Correlated
   jitter and observation delay stay test-only unless an isolated failure appears inside the 0-20 ms band the team lead specified (item 7); 0-20 ms is our stand-in for the unknown real timing.
   Consider narrowing the friction floor and the 30 ms delay tail.
4. **One student for objectives 2 + 3 + 4**: teacher = m18v + the objective-2 calf rule (+ the objective-3 stance rule
   once qualified), environment = m18v's recipe + the accepted objective-4 changes, copy stage from the parent, then
   every gate of all three objectives on the exported policy.
5. **Gates** (training machine, parent and student paired, shared scenario / noise / jitter draws, 12 fresh seeds per
   cell and mode, modes = 0 ms, fixed 20 ms, per-tick 0-20 ms jitter):
   - zero self-contacts, falls or missed finishes in every gated cell and mode (correlated and observation-delay
     modes on dash and braking too);
   - under jitter, the worst same-side wheel-to-wheel gap >= the parent's same-cell fixed-20 ms minimum minus 3 mm
     (floored at 3 mm; parent's 0 ms value if it contacts at 20 ms);
   - no new body contacts, no lost battery passes (bars / steps / mixed excluded), yaw / stopping / push recovery not
     worse;
   - speed: paired peak, sustained speed and 100 m time in all three modes, no reproducible loss.
6. **Close** when the gates pass and the paper list is exercised: Xie / Tan sweep done, Dai jitter trial done, the
   Sandha and Hwangbo recorded as not implementable without hardware, with the stand-ins used.

## No hardware (team lead, 3 Dec: "this is not possible we dont have the hardware")
Everything closes in simulation. Unknown real timing and actuator response are covered by ranges, not by
measurement: delay 0-20 ms fixed and jittered (item 7's own band, plus 30 ms as stress), leg torque x 0.8-1.1,
kp / kd x 0.8 / 1.2 in the evaluator only, the organiser's measured leg curve. Claims are worded as "robust
in simulation across these ranges", never as hardware results.

## Autopilot update before implementation (3 Dec ~16:10)
- **Parent = m20b @5033** (objective-2 checkpoint; objective 3 left it unchanged).
- From objective 2: a copy stage that puts new labels on every row lost 10 cm blocks (m20); restricting the new
  labels to flat, unloaded, straight rows (XT_D2_E_FLAT=1, XT_D2_BAND_W=-1) kept them (m20b). Any objective-4 training
  change keeps the parent's labels on obstacle / rough / loaded rows the same way.
- From objective 3: launch / dash costs of a few hundredths of a second appear easily and need >= 36 paired dash seeds
  to see; every objective-4 candidate is judged on 36 paired seeds at 0 / 20 ms and under jitter.
- Tools ready: `collab/obj4/patch_obj4_eval.py` (evaluator copy `scripts/eval_obj4.py`: XT_LAT_TAU_MS correlated
  jitter, XT_OBS_LAG_FIX / XT_OBS_LAG_P stale sensors, wheel_gap_min_mm metric; default runs bit-identical) and
  `collab/obj4/sweep4.py` (17 factors x 7 gated cells x 12 seeds = 1,428 runs per model).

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

## Autopilot: m22 result, mechanism, promotion (3 Dec ~19:00)
- m22 vs m20b (same seeds): nominal dash 0/12 failures (m20b 1), smallest wheel gap 189 vs 172 mm; 36 paired dashes
  equal at 0 ms, 0.026 s faster at 20 ms; calves / braking a bit smoother; slopes +0.01-0.02; battery 257 vs 258/306;
  uneven 8 cm at fixed 20 ms on 36 fresh seeds 32 vs 30/36. Drifting delay: tau 100 ms dash / push / brake 6 / 7 / 4
  (m20b 10 / 9 / 1), tau 500 ms 6 / 3 / 2 (3 / 3 / 0): not fixed overall (28 vs 26 failures).
- Mechanism (`collab/obj4/diag_drift.py` on full traces): every failure is a same-side front-rear wheel touch. The
  same-side wheel distance swings ~300-990 mm each stride; the touch comes ~80-160 ms after the delay jumps UP to ~20 ms
  mid-sprint. A constant 20 ms is fine, so the problem is the adaptation transient of a blind policy that infers the
  delay from 0.12 s of history.
- Decision (Codex 232 criteria): **m22 @5342 is the objective-4 checkpoint**, drifting delay recorded as partly open.
- Follow-up m22b: from m22, drifting delay on 60 % of envs with hold 50-300 ms (the failing regime), copy x0.05 there.

## m22b (3 Dec ~19:50): rejected
From m22, drifting delay on 60 % of envs (hold 50-300 ms), copy x0.05: drifting-delay failures 19 vs m22's 28, but new failures in cells m22 passes (per-step jitter dash 2/12, fixed 20 ms on 4 cm uneven 2/12) and a closer nominal wheel gap (168 vs 189 mm). m22 stays the checkpoint; drifting delay remains open.

## Drifting-delay fix plan (4 Dec, Claude + Codex rounds 233-234): see collab/235_drift_fix_plan_final.md
Replay study (scripted delay jumps over one stride vs sham) -> sprint-only drift + 220 mm post-rise wheel-gap hinge fine-tune from m22 (with an equal-budget control continuation) -> gates (fewer drift touches, no new failures, gap >= 189 mm, battery >= 257, 36 paired dashes not slower) -> offline lag-probe (6 / 8 / 12 frames) before any architecture change.
