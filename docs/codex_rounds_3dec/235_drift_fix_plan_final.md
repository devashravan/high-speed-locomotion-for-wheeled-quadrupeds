# 235 — Drifting-delay fix: final plan (Claude 233 + Codex 233, debate 234; 4 Dec)

Problem: under an actuator delay that drifts inside a run (0-20 ms, held ~100 ms), the same-side front and rear wheels
touch in the sprint, ~80-160 ms after the delay jumps UP to ~20 ms (m22 @5342: dash / push / brake 6 / 7 / 4 failures of
12 at tau 100 ms, 6 / 3 / 2 at 500 ms). Constant 20 ms and per-step jitter are fine: it is the adaptation transient.

Papers (closing list): Li et al. IJRR 2025 (short + long histories), Sandha et al. CoRL 2020 (delay-aware control),
Wikman et al. ICML 2026 (unobservable switching delays), Gravina et al. 2026 (training-only supervision).

## Steps
1. **Replay study (decides whether to train).** Evaluator option for a scripted delay schedule: 3 ms, then 20 ms held
   200 ms from onset t0, then 3 ms; t0 swept over one stride at 7 m/s in 20 ms steps; paired with a constant-3 ms sham on
   identical terrain / noise / pushes (same pre-jump state); m22 and m20b. Report per phase the minimum same-side gap in
   the 200 ms after t0 and its paired difference from the sham, contacts, speed, applied-target check.
   Proceed if m22 repeatedly drops into < 220 mm vs the sham or adds contacts; skip the fine-tune if the lower-tail gaps
   match the sham with no added contacts; repeat ambiguous phases.
2. **Fine-tune m22 (one short run + an equal-budget unmodified m22 continuation as the control).** Drift only on
   straight, flat sprint rows (command > 5.5 m/s, ~20 % of envs): rises to 15-20 ms held 60-200 ms, copy weight x0.1 on
   those rows; every other row drift-free and anchored to m22 at x1. Hinge penalty on the minimum same-side
   wheel-centre distance (both sides, every physics substep, wheel-body world positions) below **220 mm**, active for
   200 ms after a delay rise >= 10 ms ending >= 15 ms, gate latched at onset when the command is > 5 m/s (so it stays
   on if the command drops into braking).
3. **Gates (every candidate, vs m22 on the same seeds).**
   - Drift: fewer contacts and better lower-tail clearance on held-out scripted phases / seeds / schedules; fewer
     failures at each of tau 100 and 500 ms (dash / push / brake reported separately); confirmed on fresh seeds.
   - Regressions: contacts and missed finishes count as failures; no new failures in parent-pass nominal, per-step
     jitter, fixed 20 ms, uneven 4 / 8 cm and blocks cells; nominal minimum same-side gap >= 189 mm; battery
     (306 cases, no bars / step / mixed) >= m22's 257.
   - Speed and limits: 36 paired 100 m dashes at 0 and at 20 ms: mean peak >= m22 and mean 100 m time <= m22, with paired
     deltas and intervals; torque <= 95 % of the DC envelope at every physics step; wheel target <= ~41 rad/s; deploy
     gains fixed.
4. **Offline probe before any architecture change.** Causal regressors on m22 traces predicting the current lag from
   6 / 8 / 12 frames of actor-available signals; held-out MAE vs a constant baseline (also right after rises); a rise
   detector on each estimate: coverage and lead time to the first 220 mm crossing at matched false-alarm rates (shams,
   fixed 20 ms, jitter, pushes, braking), counting only detections with >= 40 ms lead.
   If the fine-tune passes: adopt it. If not: check with an oracle (correction timed from the true jump) that a
   correction can widen the gap in time; build a 6-frame teacher if 6 frames give actionable lead; extend the history
   only if 8 / 12 frames reproducibly improve actionable coverage. If the oracle or the probe fails: keep m22 and
   document the residual drift risk.

## Step 1 result (4 Dec)
Replay: m22 touches in 56 / 90 jump windows (sham 0), mean paired min-gap drop -110 mm (lowest 151 mm); m20b 56 / 90, -119 mm; nearly all stride phases fail. Decision rule met: proceed to step 2. The replay (replay.py) is the held-out gate for step 2.
