# 40: agreed plan, speed at 0 and 20 ms on the 33-35 rad/s wheel plus sim-to-real (Claude + Codex, 4 Dec 2026)

## Sources

- Facts: `40_facts.md`.
- Analysis and Claude's proposal: `40_m35_m36_analysis.md`.
- Codex's plan: `40_plan_codex.md`.
- Cross-critique: `40_discussion_codex_r1.md`. Agreement was reached in one round.

## Where we start

On the 33-35 rad/s wheel, no checkpoint is best at both delays:
- **m36 @6797** is fastest at 0 ms: D33 18.0 s.
- **R33 @119** is fastest at 15-20 ms: D33 18.1 s at 20 ms, against m36's 19.3 s.

Until a merged checkpoint passes the gates below, carry both as hardware candidates. The measured loop delay picks between them.

## Fixed in every stage

- **Deploy contract unchanged:** actor observations and history, network, action layout and scales, wheel clip ±45, 50 Hz, PD gains.
- **Delay, plant and scenario tags** only select training rows and labels. They are never actor or critic inputs.
- **Wheel plant:** `wheel_plant` at the measured endpoints, with D and N balanced plus mixed plants between them, and a 10 % nominal-wheel slice. The no-load speed is recomputed whenever damping or friction changes at fixed free spin.
- **Training delay mix:** 0/10/15/20/30 ms at 25/15/20/25/15 % (r14d's mix). It is reweighted once hardware timing is measured.
- **Donor labels:** used only on cells where the donor is clean in closed-loop replay on that plant, delay and command. Unqualified cells keep parent labels or PPO.
- **Logging:** BC / PPO gradient ratio and cosine per row family.
- **Seeds:** 2 per cell for screens, 6 for promotion, 8 for the finalist, on held-out seeds kept out of checkpoint selection.
- **Reporting:** paired differences, failure and contact counts, signed held-speed error. Both braking laws; flip is primary.
- **Screens:** the four plants at 0 / 5 / 10 / 15 / 20 ms. 5 and 10 ms are transition cells.

## Stage 1: reciprocal speed transfer (two pilots in parallel, 200 updates each, up to +100 for the leader)

| | Pilot A | Pilot B |
|---|---|---|
| base | m36 @6797, m-line trainer (TrackBCPPO) | R33 @119, r14 trainer |
| own labels | 0 ms (and 5 ms after a clean replay) | delayed rows |
| donor labels | R33 at 15-20 ms on qualified straight dash and tracking rows; 10 / 30 ms only where qualified | m36 at 0 ms on straight dash rows |
| mid band 2-6.5 | calibrated m36 at 0 ms, R33 on qualified delayed rows | own, plus m36 at 0 ms if better |

- **Row mix:** about 50 % straight dash rows (cmd 6.5-7), 25 % straight tracking (4-6.5), 25 % retention (launch, stand, steering, obstacles, recovery).
- **Cross-policy labels** taper over the last 50 updates. PPO owns further sprint gains.
- **Screens** at 50 / 100 / 200 updates.
- **Diagnostic:** look for similar actor histories that receive divergent donor actions near the label boundary. This tests whether the actor can infer the delay.
- **Shake rule:** narrowed only if calibrated 0 ms mid rms stays above 0.20 and an ablation ties the bias to the rule. The W-relative wheel bound is the other suspect.

**Promotion gate** (6 seeds, all four plants, zero dash falls or self-contact):
- 0 ms ≤ m36 + 0.1 s (D33 / D35 / N33 / N35 = 18.0 / 17.6 / 17.8 / 17.4 s);
- 15 ms ≤ R33 + 0.2 s (17.9 / 17.2 / 17.4 / 16.9 s);
- 20 ms ≤ R33 + 0.2 s (18.1 / 17.2 / 17.4 / 17.0 s);
- nominal mid rms ≤ 0.20 at 0 and 20 ms, and held-speed error ≤ 0.25 m/s at cmd 5.5-6.5 (m36: 0.28 rms, error 0.5-0.7);
- grass ≤ 8/96 and not worse than m36's 10/96; obstacles ≥ 23/36.

Stretch goals: a 0.15 s paired mean gain at both 0 and 20 ms; grass ≤ 4/96. W1 c remains the 0 ms challenger on D35 and N35.

**If both pilots stall:** keep m36 and R33 as separate candidates and choose once the hardware delay is measured.

## Stage 2: delayed-gait hardening (on the Stage 1 leader, or R33 if neither qualifies)

- **Block 1 (120 updates):**
  - leg kd ×0.7-1.3, kp ×0.85-1.15;
  - delay jumps (0→20 and 0→30 ms), drops and jitter, during launch and steady sprint.
- **Block 2 (120 updates):**
  - sensor age varied independently of actuator delay, including 10 and 20 ms sensor age on top of 20 ms actuator delay;
  - first-order motor lag;
  - policy-step jitter, using the measured distributions.
- **Row split:** half clean constant-delay rows, half stress rows.
- **Labels and losses:** per-delay BC only on qualified clean cells. PPO, with contact and peak-tilt penalties, on jump and recovery windows.

**Gate** (nominal mismatch replay, then repeated on the new plants):
- low kd at 20 ms and 10 ms sensor + 20 ms actuator: each ≤ 17.2 s with zero self-contact (r14d 16.7);
- 20 ms sensor + 20 ms actuator: ≤ 19.3 s (r14d 18.8, m36 21.5);
- delay jump: zero falls, peak pitch ≤ 20°, no rise in drop or jitter contacts;
- Stage 1 gates still hold.

## Stage 3: loaded corner stops and turns (pilot in parallel with Stages 1-2, then integrated)

- **Pilot base:** r14d @89, or R33 if the owner approves its payload cells. 200 updates. The recipe is then transferred to the Stage 2 leader for 150-200 updates.
- **Rows:** about 30 % payload rows:
  - 10 kg at the evaluator's corner placements;
  - stops from 3 / 5 / 7 m/s, turns at about 4 m/s with both yaw signs;
  - nominal and all four plants, at 0 / 15 / 20 ms;
  - matched unloaded rows.

  The stop cue comes only after the entry speed is reached.
- **Labels and losses:**
  - r14d turn labels where its replay is clean;
  - a brake-and-hold rule teacher on stops, qualified in closed loop first;
  - PPO on stop cells where no teacher qualifies.

**Gate:**
- pilot: fewer than 20/85 nominal payload falls, and half the paired m36 falls on the new plants;
- final: zero falls and zero self-contact on the full corner stop and turn matrix;
- entry speed within 5 %, settle within 2 s, stop distance ≤ 1 s of entry-speed travel, peak tilt < 35°, loaded 30 s hold drift ≤ 0.30 m;
- earlier gates still hold.

## Stage 4: 30° slope, then grass (100 + 100 updates, separate blocks)

- **Slope:** about 20 % slope rows, oversampling 30° at 4-5 m/s, with ramp entry and exit, both headings and both braking laws. m22 slope labels where qualified.
  - Gate: zero falls or trunk contact on repeated 30° cells under both laws.
- **Grass:** about 20 % turf rows, varying friction, compliance and bump geometry around the measured turf. m22 labels only on clean, speed-qualified rows, plus a wheel-wheel contact penalty.
  - Gate: ≤ 8/96 with no falls, and no surface where the median dash is more than 0.2 s slower than m36.
- Obstacles stay ≥ 23/36 (target m35's 25/36).

## Stage 5: battery sag and the remaining mismatch (120 + 100 updates)

- **Block 1: battery.** Correlated wheel no-load speed and torque from measured voltage behaviour, with a separate leg sag model. Stress cases: no-load −20 % and torque −30 %. Free spin falls with voltage.
- **Block 2: residual mismatch.** Per-joint kp / kd and torque spread, leg and wheel friction, mass, armature, tyre radius, plus leg-push recovery rows. One family at a time is evaluated before combinations.

**Gate at 20 ms:**
- no-load −20 % ≤ 20.2 s; torque −30 % ≤ 18.3 s; both clean;
- damping ×3 ≤ 18.1 / 18.2 s at 0 / 20 ms;
- leg-push falls ≤ 2/12;
- zero falls on the mismatch dash cells;
- all earlier gates still hold.

## Final selection

1. Replicate the promoted recipe on a second training seed.
2. Rerun the held-out battery with the exported actor.
3. Rank by 100 m time under the measured hardware timing and battery, reporting 0, 15 and 20 ms separately.
4. Confirm repeatability, tracking and corner braking in controlled hardware runs before full-distance runs.

## Measurements the hardware team should take (they do not block Stage 1)

- **Loop timing:** sensor age, inference and dispatch time, command-to-motor response at 50 Hz, with median, tails and jumps.
- **Wheel:** spin-down with a Coulomb plus viscous fit; free spin and loaded torque-speed at full and low battery.
- **Robot:** mass, payload location, tyre radius.

## Needs the owner's decision before launch

1. Go-ahead for Stage 1: two pilots of 200 updates, about 1.5 h each on one GPU, in parallel. A Stage 3 pilot can run at the same time.
2. Whether to run the missing R33 evaluation cells (10 / 30 ms, mid band, payload) to qualify it as a donor. Without them, Pilot A uses R33 labels only at 15-20 ms on straight rows.
