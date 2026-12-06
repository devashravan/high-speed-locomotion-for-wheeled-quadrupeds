# 48: rear-knee extended stop, check of the external analysis (6 Dec 2026)

**Question:** an analysis from another session says every model's rear knee goes past its extended stop (−0.86 rad)
for about 10 % of the dash. How much of it holds, and what should change?

**Sources:**
- the kept dash traces of the `run_limits` delay cells (D33 + N35, 2 seeds, 0 / 20 ms) for m38a, F6, m36b, d1b and
  m38a_wv2;
- new local dashes (D33, 2 seeds, 0 / 20 ms, measured curve, brake flip) of m38a @7595 and F6 @299 with three new
  evaluator options (`eval_critic/eval_critic_dhav1w.py`):
  - `--joint-limit-solref` / `--joint-limit-solimp`: leg joint-limit stiffness;
  - `--stop-derate MARGIN KP_FACTOR`: assumed driver stop protection;
  - `--leg-target-clip-range`: a driver that clamps leg targets to the joint range.

## What holds

| Claim | Check | Verdict |
|---|---|---|
| Every model's rear knee sits at or past the extended stop for a large share of the dash | within 0.05 rad: 13-16 % of the dash; > 0.01 rad past: 9-13 %; peak 0.14-0.18 rad past. Same in all five models. Only the rear calves come near any stop. | **true** |
| The calf clamps (knee-fold floor) don't touch it | they act on the folded end (−2.2 / −2.0) | **true** |
| The joint range is the real one | MJCF knee range −2.80 to −0.86 | MJCF confirmed; the maker's spec was not checked here |
| The simulated limit is soft | the MJCF sets no `solreflimit` / `solimplimit`, so MuJoCo's default applies (solref 0.02 1, solimp 0.9 0.95 0.001), the same in training and evaluation | **true** |
| The derating law is a guess | not in any of our tools until now; the judge's wording does not give a threshold or factor | **true** |
| Sample-size caution (4 / 6 vs 0 / 6) | Fisher exact p ≈ 0.06 | **fair** |

## What does not hold

1. **The policy does not push into the stop.** In the traces the rear-calf target is past −0.86 for 30 % of the dash, by
   up to 0.46-0.57 rad. But that happens only in the extension drive, while the knee is still folded (−1.6 to −1.8).
   - At every tick where the knee is past the stop, the target is already back inside the range (0 % overlap).
   - At those ticks the motor pulls back toward folding (−12 to −18 N m).

   The overshoot is momentum: the knee reaches the stop at 17-19 rad/s, about 1.5× its zero-torque speed. On the
   speed-limited curve the motor can only brake it at about −10 N m, so the soft limit absorbs the rest.
2. **It is not push-off stroke.** The rear wheel is in the air on 100 % of the past-stop ticks at 0 ms, and 81-94 %
   at 20 ms. The overshoot is at the end of the swing, so a hard stop does not shorten the stance push.
3. **A stiffer stop costs nothing.**

   | 100 m, mean of 2 seeds | m38a 0 ms | m38a 20 ms | F6 0 ms | F6 20 ms |
   |---|---|---|---|---|
   | default soft limit | 18.97 | 19.63 | 18.07 | 17.72 |
   | stiff limit, solref 0.01, solimp 0.95 0.99 | 18.82 (1 seed) | – | 18.11 (1 seed) | – |
   | direct stiffness −20000 −60 | 18.89 | 19.25 | 18.09 | 17.62 |

   The penetration drops from 0.14-0.17 to 0.07-0.12 rad, and there are no falls or self-contacts.

## The real hardware risks (both unverified, both for xTerra)

**A. Impact at the stop.** On hardware the rear knee would hit a mechanical end stop at about 17-19 rad/s, twice per
stride per rear leg, for the whole dash. Simulation does not model the impact load on the gearbox and linkage.

**B. Driver behaviour near the stop.** Neither of these is in training:

| 100 m, mean of 2 seeds; falls F / self-contacts S | m38a 0 ms | m38a 20 ms | F6 0 ms | F6 20 ms |
|---|---|---|---|---|
| baseline | 18.97 | 19.63 | 18.07 | 17.72 |
| targets clamped to the joint range | 20.08 | 20.05 | 19.28 | 18.41 |
| kp ×0.5 within 0.05 rad | 19.26 | 20.04 | 18.12 | 17.95 |
| kp ×0.3 within 0.03 rad | 20.15 | 20.66 | 18.38 | 18.96, 1 S |
| kp ×0.3 within 0.05 rad | 20.33 | 20.78 | 18.44 | 18.80 |
| kp ×0.3 within 0.10 rad | 20.75 | 21.14 | 18.54 | **58.86, 1 F 1 S** |
| kp ×0.2 within 0.05 rad | 22.85 | 23.72 | 21.49, 2 S | **59.78, 1 F 1 S** |

- **Clamped targets** cost both policies 0.4-1.2 s, with no falls. With targets clamped, a tick has some leg target
  out of range 62-65 % of the time. Every model drives the rear calf past −0.86, and F6 the front calf too
  (21 % of ticks).
- **Derating:**
  - the speed ranking holds across all variants: m38a loses 1.2-1.8 s at kp ×0.3, F6 0.3-1.2 s;
  - **the safety ranking is the reverse:** m38a has no falls or contacts in any variant, while F6 falls at 20 ms in
    the two harsher variants (1 of 2 seeds each).

  So "F6 is derating-tolerant" holds for time under mild laws, not for safety.
- The external analysis's m38 / m38b1 / m38b2 numbers are not in our batteries and were not rechecked.

## What to change

1. **Ask xTerra** before any retraining. These three answers decide whether there is a problem:
   - Does the knee driver clamp position targets to the joint range, or reject or flag targets past it?
   - What is the stop-protection law: threshold, kp factor, how it recovers?
   - Is the knee's extended end stop rated for repeated impacts at about 18 rad/s? Is there a rubber bumper?
2. **Battery:** add the three driver variants as standing cells, so every candidate (plan 47 included) is gated on
   them against m38a: clamped targets; kp ×0.3 within 0.05; kp ×0.5 within 0.1.
3. **Training: only if xTerra confirms a clamp, a derating law or an impact limit.** A new stage that trains with what
   they confirm:
   - the clamp itself (targets clipped to the range in the action term);
   - `leg_motor_dr` with a stop-derating draw;
   - a stiffer joint limit;
   - a hinge on rear-knee extension speed near the stop, so the swing brakes before the stop instead of hitting it.

   Clamping the calf at deploy without retraining (the "rear-calf floor" idea) costs 0.4-1.2 s even at −0.86, and
   more at −0.95. Don't do it untrained.
4. **No change to the candidate choice on this basis alone.** m38a is the safer one under every assumed law; F6 is
   faster but falls under the harsher ones at 20 ms.

## Can the policy stay out of the stop zone? (6 Dec, owner: the hardware side will not adapt; the policy must handle it)

**Teacher screen** (`eval_critic/knee_wrap.py`, D33, 2 seeds; 100 m, then the same with kp ×0.3 within 0.05 rad):

| Wrapper on the rear calf | m38a 0 / 20 ms | under derating | near-stop share |
|---|---|---|---|
| none | 18.97 / 19.63 | 20.33 / 20.78 | 0.14 / 0.17 |
| target cap −1.0 | 21.29 / 20.34 | 21.29 / 21.22 | 0.00 / 0.13 |
| early brake (three settings) | 18.87-18.97 / 19.55-19.63 | 19.90-20.49 / 20.79-21.62 | unchanged |

p47c behaves the same way: 18.49 / 19.24 with no wrapper, 20.64 / 19.88 with the cap.

**Forward command** (seed 0):

| Command | m38a 0 ms, near-stop share | under derating | p47c 0 ms | under derating |
|---|---|---|---|---|
| 5 | 21.95, **0.00** | 21.95 | 22.57 | 22.57 |
| 5.5 | 20.43, 0.09 | 20.80 | 21.01 | 20.97 |
| 6 | 19.35, 0.13 | 20.31 | 19.35 | 20.06 |
| 7 | 18.97, 0.14 | 20.33 | 18.49 | 19.93 |

**Conclusions:**
- **The stop contact belongs to the bounding gait.** It appears at command 5.5-6 and above, in every model.
- **Early braking cannot prevent it.** At 17-19 rad/s the motor is past its zero-torque speed, so a folding target gives
  almost no braking torque.
- **Only a weaker extension drive keeps the knee off the stop,** through a target cap or a lower command. That costs
  2-3 s, more than the derating itself would (about 1.4 s). Even with derating on every stride, full command is
  1.2-2 s faster than staying out of the zone.
- **What matters today is graceful degradation under derating.** m38a and p47c: no falls or contacts in any law.
  F6: falls at 20 ms under the harsher laws.

**Decision:**
- no knee-avoidance training today;
- the `drv@` cells stay a hard gate for the final pick;
- a stop-aware gait (trained against a stiff stop and a stop-protection law from the start) is a next-stage item, not a
  fine-tune.
