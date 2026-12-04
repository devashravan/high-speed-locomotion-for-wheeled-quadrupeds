# Gear 3 (faster gait above the trot's ceiling) — final step-by-step plan, 4 Dec ~20:00

Merged from: `reports/Fast gait options for DHAV Hy.md` (research, 4 researchers + writer), `collab/259_claude_plan.md`
(Claude), `collab/259_codex_reply.md` (Codex / GPT-6.2 Astra high), the 4 Dec library reading round in
`Desktop/Gait_Optimization_Papers.md` (DIAL gate from Codex 240) and `plans/speed_push_m36b_plan.md` (steps 1-2 approved).
Parent: m36b @6997. Nothing below has been run yet.

## What the research settled (short)
- No paper shows a trot -> bound / gallop switch raising top speed on a rigid robot; HOUND's trot 6.5 vs its gallop 4.67,
  Cheetah 2 bound 6.4. Wheeled-legged papers: nothing faster than our trot (2.15x rim speed) to copy.
- Our trot is limited by the same-side wheel gap (281-286 mm) and knee swing duty (~35 %), not by thrust. A faster gear
  must lengthen stride travel at ~4 Hz, not raise cadence.
- Gait names do not decide the wheel gap; three continuous knobs do: same-side front-hind phase lag, left-right
  relation, front/hind track offset. A pure bound has the same 0.5 lag as a textbook trot (no gap relief); m36b already
  runs at ~0.31.
- Flight arithmetic (Codex): front/hind pairs a quarter stride apart at duty 0.40-0.50 leave 25-35 % of the stride
  airborne; <= 20 % needs duty >= 0.55 or a stagger inside each pair (a four-beat, overlapping, gallop-like order).
  MIT's gallop table has 10 % flight, its bound 20 %.
- A bound here needs active pitch control (chi ~1.11, above 1), 10-20 deg pitch peak-to-peak at useful speed.
- How: a scripted closed-loop pattern teacher tuned by CMA-ES, distilled by our BC-inside-PPO recipe with the PPO term
  kept. Pure reward is rejected as the main route (no clock-free bound above ~1.7 m/s anywhere; our 750-update null).
- Rig finding (Claude, 4 Dec): `analysis/speed_limit/simcore.py` still uses the old linear motor law and a +-45 wheel clip,
  so every old rig number (7.0-7.7 trot limit, 6.45-6.81 held trot, failed bound) is on old physics.

## Steps
| # | Step | Where / time | Gate or stop rule |
|---|---|---|---|
| 0 | **Audit** on saved m36b physics logs: when / where each same-side gap is smallest (fore-aft / lateral / vertical), the gate's gap convention, which velocity the W 33-35 damper sees (wheel joint vs absolute spin: decides whether calf rotation adds free speed), contact chatter vs raw impulse, launch vs steady strides. **Phase-observability probe**: can m36b's own 6-frame observation predict stride phase? | laptop, hours | none (measurement). Decides whether track split and calf rotation stay on the list. |
| 1 | **Approved speed-push step 2** (trot comparator): identity / rear-knee swing relief / rear-thigh stance lead / both; W 34 at 0 and 20 ms, then W 35 (knee) and W 33 (wheel); then step 3 Morris + local surface if a direction passes. | laptop (2 evaluators) or Mars, 1-2 days, in parallel with 2-4 | zero setting reproduces m36b exactly; paired panel gates of speed-push step 5. |
| 2 | **Rig parity**: port the evaluator's law into the rig (measured leg curve, mirrored braking, W damping, PD, 20 ms hold, delay 0 / 20 ms); replay delayed m36b targets. | laptop, ~1 day | same contact sequence, trunk speed RMS <= 0.10 m/s, pitch RMS <= 2 deg over 0.4 s windows; STOP and fix on mismatch. |
| 3 | **Gear-3 rig** (full 3D, hold_gait / hold_robust feedback) seeded from m36b's measured footfalls and joint targets, plus knobs: fore/hind lag, independent fore and hind left-right splits, duty, stance sweep, knee return, cadence around 4.08 Hz; IMU pitch / roll feedback + touchdown-error correction of next placement and stance time. | laptop, ~1 day | m36b-timing seed holds >= 6.24 m/s for 10 s at W 34 (reference condition). |
| 4 | **Schedule search** (CMA-ES), families in this order, neutral hips first: (a) staggered overlapping four-beat (lag 0.25-0.375 with in-pair stagger, duty >= 0.55), seeds from MIT cMPC gallop table, the "16 Ways" no-flight gallop order, IRRL Bezier references; (b) lag sweep {0.5, 0.375, 0.25, 0.125} incl. hind-leading pairs; (c) low-flight bound / half-bound with pitch feedback (comparator, max 1 week); (d) pace / pronk as cheap endpoints; (e) front/hind track split only if step 0 shows the gap can benefit AND the team lead allows hip-in. Reject schedules with too much nominal flight before simulating. | Mars CPU (<= 20 processes) + laptop, 2-4 days | a family continues only if it holds 10 s at W 34, starts from the running trot, and beats the best legal trot (step 1 result or m36b) on repeated trunk peak AND 100 m at both delays, with every joint < 35 % at >= 95 % torque, gap >= parent, 0 self-contacts, flight <= ceiling. Higher peak from a stumble / declining cruise is discarded. If none passes: park gear 3, record the limiting measurement, keep the trot. |
| 5 | **Optimal-gait libraries, only where they answer a named question** (none on the critical path): same day: extract timing tables from Cheetah-Software cMPC, TOWR, IRRL into step 4 seeds. DIAL-MPC (2 working days incl. set-up, Mars): only if step 4 finds speed but no stable feedback; Codex 240 gate with m36b instead of g1 (day 1: replay parity; day 2: median paired peak >= +0.20 m/s at W 34 / 20 ms on 6 held-out seeds over >= 3 strides, full 100 m at both delays, all gates, and beats an equal-budget simple search). Horizon / CasADi sagittal periodic TO (2-4 days): only if a contact-order question stays open. Crocoddyl / Aligator, MJPC, OCS2 full stacks: not used (weeks, no rolling contact parity); OCS2 rolling-velocity continuity formula may become a touchdown rule. | as listed | per-tool stop rules in `collab/259_codex_reply.md`. |
| 6 | **Switch design** in the teacher wrapper: engage only on straight, level, unloaded sprint rows when delivered demand exceeds the trot's calibrated envelope and stride-averaged acceleration has flattened; start at a real touchdown, morph offsets / duty / sweep over several strides along the shortest cyclic path; lower exit threshold, reverse the morph on falling demand; recovery overrides on disturbed contact, roll, steering. Calibrate the envelope vs command, W, delay; read both original and delivered command (X6 clamps at 7). | laptop, days | no chatter, no launch loss, no delayed braking, re-entry and premature shifts clean at both delays. |
| 7 | **Promotion before any training**: speed-push step 5 rules on >= 36 paired seeds per W / delay; first milestone W 34 peak >= 6.6 and 100 m <= 17.3 s; sentinel cells (slopes, uneven, blocks, pushes, payload, yaw). Drift-delay self-contacts reported separately (parent already 13 / 21 / 22 of 36). | laptop + Mars | all must pass; team lead's go before training. |
| 8 | **Distil** on Mars: resume m36b @6997 via m36_setup; gear-3 labels on sprint rows, trot / transition teacher on launch and exit, rt3r25 on rough, m26 holds; PPO kept; random entry phase; failed transitions relabelled; <= 300 updates + matched m36b continuation; checks every 100. Before training, check label aliasing (similar 6-frame histories with conflicting labels); if aliased, simplify to observable event feedback. No privileged switch or clock exported. | Mars, 1-2 days | last passing export. |
| 9 | **Qualification**: W 33.5 / 34.5, held-out W 31-38, vx -1..7, vy, wz, brake, pushes, drifting delay, 10 kg payload, wheel torque x0.95 / 0.90. Fallbacks: speed-push step 8 plain PPO (equal budget); privileged-clock PPO teacher only for a viable schedule the scripted feedback cannot track. | laptop + Mars | as in speed-push step 7. |

## Decisions (team lead, 4 Dec ~20:05: "flight time can be upto 35-40% if it looks stable enough / we would anyway use
## that high speeds on flat ground only / lets fkin start")
1. Flight ceiling for gear 3: up to 35-40 % airborne if stable. So the quarter-stride paired gait at duty 0.40-0.50
   (25-35 % flight) is inside the ceiling; the in-pair stagger is no longer required.
2. Gear 3 is for flat ground only (engage only on flat, unloaded, straight sprint rows).
3. Bound family: comparator (no answer on pitch amplitude yet; show him the measured pitch).
4. Track split: only if step 0 shows it helps (to be shown to him first). Step 1 runs in parallel with steps 0, 2, 3.
