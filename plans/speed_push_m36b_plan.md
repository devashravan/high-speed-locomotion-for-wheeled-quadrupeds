# Speed push from m36b @6997 — merged plan (Claude draft + Codex 258, 4 Dec ~18:30). Awaiting the team lead's go.

Sources: `collab/258_brief_speed_push.md` (Claude draft), `collab/258_codex_reply.md` (Codex).

## Where m36b stands (W = wheel limit, rad/s)
- Peak 6.41-6.49 / 6.37-6.41 / 6.28-6.32 at W 35 / 34 / 33. 100 m 17.46-17.58 / 17.66-17.76 / 17.88-17.96 s. At 20 ms
  (W 34): peak 5.75, 100 m 19.06 s.
- Motor duty (share of the dash at >= 95 % torque; rule < 35 %, +0.3 allowed): knee 33.9-35.3 % (BINDING), thigh 20-21 %,
  wheel 22-30 %, hip 0 %.
- Codex, from the saved W 34 traces:
  - In the late sprint the rear knee is at >= 95 % torque ~40 % of the time.
  - 96-97 % of those samples fall in SWING (reversal), not in push.
  - The rear thighs give ~+95 W per loaded thigh and are at the limit in only 4 % of their positive-work samples.
  - Airborne 14.5-14.8 % at 0 ms but 1.2 % at 20 ms; thigh frequency ~4.1 Hz.
- Physics check: W 34 x 0.086 m = 2.92 m/s nominal rim speed; everything above that comes from the legs, slip and sweep.

## Target
W 34 peak >= 6.6 and 100 m <= 17.3 s as the first milestone, with every cell no worse than m36b paired. 6.9 stays open:
it is about 8 % over m36b and needs a gait change; no ceiling is claimed until the trials flatten out.

## Steps
1. **Paired baseline and gait audit** of m36b (W 33 / 34 / 35, 0 / 20 ms, 36 seeds):
   - peak, cruise, 20 m, 20-100 m, 100 m;
   - per-leg contact / swing timing, touchdown braking and propulsive impulse, wheel rim vs ground slip, pitch, clearance.

   Also run the drifting-delay replay (objective 4's 3 -> 20 ms jump) as an early rejection test.
2. **Four teachers on matched seeds**: identity / rear-knee swing relief (smoother, earlier return before the reversal) /
   rear-thigh stance-timing lead (phase-dependent, not a bigger stride amplitude) / both.
   - Screen at W 34 with both delays, then W 35 for knee duty and W 33 for wheel duty.
   - The zero setting must reproduce m36b exactly.
3. **Morris screen, then a local response surface** on relief phase / strength, thigh phase and stance excursion.
   - The gated command boost is a separate ablation; log the command actually delivered, because X6 clamps at 7.
   - Reject candidates that close the same-side wheel gap or calf-hip / trunk clearance.
4. **Only if step 3 plateaus — wheel drag and flight** (obj5 step 3c): ease wheel drag while unloaded, match the rim
   speed at touchdown, then small changes in unloading / touchdown timing. Keep only changes that reduce braking impulse
   or add distance per stride, survive 20 ms and keep clearance.
5. **Promotion rules** (paired against m36b, a locked panel of >= 36 seeds per W and delay):
   - no loss in any cell's peak, 20 m or 100 m;
   - wheel gap per seed >= the paired parent (worst and 5th percentile published);
   - 0 self-contacts;
   - every joint < 35 % (knee +0.3 allowed only where m36b already needs it), reported unrounded;
   - sentinel cells unchanged: slopes 3.48 / 2.17, uneven 4 cm 4.03, blocks 5 cm 3.32, blocks 10 cm (108 runs) <= 14
     failures, pushes, 10 kg payload, high-friction yaw.
6. **Distil only a passing teacher**:
   - resume m36b @6997;
   - explicit teacher routing: the speed teacher on flat, unloaded, straight sprint rows; rt3r25 on rough and climbs;
     m26 holds as before;
   - at most 300 updates, plus a matched m36b continuation control;
   - checks every 100 updates including laptop motor logs, watching the knee creep;
   - keep the last passing export.
7. **Qualification**:
   - W 33.5 / 34.5;
   - held-out W 31 / 32 / 36 / 37 / 38 (never tuned on);
   - vx -1..7, vy, wz, brake, pushes, drifting delay;
   - 10 kg payload;
   - wheel torque x 0.95 / 0.90.
8. **Fallback if the teachers stall:** the organiser's plain PPO route (W lowered per iteration, low-weight copy, no
   teacher), at the same budget.

## Status of the 4 Dec objective-5 plan (`plans/obj5_wheel_limit_plan.md`)
| step | status |
|---|---|
| 1 wheel rule / torque check | done: rule set by the team lead (< 35 % at >= 95 % torque, wheels too) |
| 2 folded x1.122 start | replaced by W-randomised training (m28 onward) |
| 3a earlier stride / demand teacher | done as X6 command feedback (T6 folded the knee, dropped) |
| 3b longer stance sweep, rear-thigh timing | NOT done -> steps 2-3 above |
| 3c wheel load / flight share | NOT done -> step 4 above |
| 4 training | done (m29 ... m36b) |
| 5 qualification | partly: W 33-35 / 28, battery, 108-run blocks / push; held-out W, command sweeps, drifting delay -> step 7 |
| 6 plain PPO route | not done -> step 8 (fallback) |
| 7 drift fix (objective 4 detector) on the objective-5 checkpoint | not done -> early rejection test in step 1; retrain after the speed checkpoint is chosen |

Later objectives (4 Dec order): 6 payload, 7 high-friction yaw, 8 terrain speed. Terrain speed was largely done today
(m36b: uneven 4 cm 2.99 -> 4.03, blocks 5 cm 2.57 -> 3.32). Codex: protect 6-8 with sentinel cells during the speed push
and work on them after the flat-speed checkpoint is chosen.
