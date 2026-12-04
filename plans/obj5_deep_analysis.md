# Objective 5 — deep analysis: what the 33-35 rad/s wheel changed, what was already broken, what to fix

4 Dec 2026. Every number below is measured in this session and the file that produced it is named. Laptop evaluator
(`rith-eval-local`), measured leg curve, mirrored braking, wheel limit W by damping, 0 ms delay unless stated.
"Motor rule" = team lead's rule: every joint at ≥ 95 % of its signed torque limit for < 35 % of the dash. The dash is
counted from the command step to 100 m (`collab/obj5/rt_rules.py`, corrected after Codex 245).

---

## 1. Where we really are

| model | wheel W | peak (m/s) | 100 m (s) | worst thigh / knee / wheel at ≥ 95 % | rule | source |
|---|---|---|---|---|---|---|
| m22 @5342 (fastest before 4 Dec) | 40 | 6.89-6.91 | 16.46-16.53 | 21 / **36** / 31-33 % | FAIL (knee) | `rt_runs/id/subon_w40_*`, `rt_rules.py` |
| m14 @3289 (1 Dec submission) | 40 | 6.42-6.51 | 17.25-17.36 | 13 / 30.5 / 27-29 % | **PASS** | `rt_runs/m14/subon_w40_*` |
| m22 on the new wheel | 34 | 3.85-3.93 | 27.5-27.9 | — | — | `rt_runs/id/subon_w34_*` |
| m26 @6000 (best of our line) | 34 | 6.47 (12 seeds) | 17.51 (12 seeds) | 25-26 / **37.5-38.2** / **43-46** % (@6050) | FAIL | `zero5_m26_6000.json`, `rt_runs/m26` |
| model_5500 (friend's ww1) | 34 | 6.54-6.57 | 17.19-17.33 | 23-24 / **36.8-37.1** / **95.6-96.3** % | FAIL | `rt_runs/x5500`, `x5500_rules.log` |

Reading:
- On the new wheel, model_5500 is as fast as our compliant submission m14 was on the OLD wheel (17.27 vs 17.32 s).
- What the wheel change took away is m22's edge (16.5 s). m22 already broke the knee rule on the old wheel.
- No model of the m15 → m22 speed line has passed the motor rule. m14 did, at 6.47 m/s.

## 2. What the slower wheel does — physics, not a policy bug

**2a. The kit's definition matches ours.** The kit sets the wheel's "actual max" as `WHEEL_MAX_SPEED` (40), turned into
the wheel joint damping `(14 (1 − W/45) − 0.2) / W`. No-load 45, effort 14 and kd 0.5 are unchanged
(`research_notes/TG teacher design/gait_feasibility.md` quoting `dhav1w_constants.py:40-63`). The organiser's
"max wheel speed (actual, not no load) 33-35" is that variable, so our W 33-35 is the judge's setting.

**2b. Near its top speed, the slower wheel spends almost all of its motor on its own losses**
(`collab/obj5/wheel_physics.py`). Losses (damping × w + 0.2 N·m) as a share of the motor limit 14 (1 − w/45):

| wheel speed | W 40 (old) | W 35 | W 34 | W 33 |
|---|---|---|---|---|
| 0.80 W | 32 % | 48 % | 50 % | 52 % |
| 0.90 W | 51 % | 67 % | 69 % | 71 % |
| 0.93 W | 60 % | 75 % | 77 % | 78 % |
| 0.95 W | 68 % | 81 % | 83 % | 84 % |
| 0.97 W | 79 % | 88 % | 89 % | 90 % |

Traction left before the 95 % line, at W 34:

| wheel speed | traction left |
|---|---|
| 0.90 W | 1.16 N·m |
| 0.95 W | 0.49 N·m |
| 0.97 W | 0.23 N·m |

So any forward push near the top speed is at ≥ 95 % of the limit, and it gives very little push.

**2c. Measured: where the saturated wheel time happens.** Seed 0, all four wheels, dash window:

| model | wheel ticks at ≥ 95 % | of those at ≥ 0.9 W | of those at ≥ 0.95 W | forward drive |
|---|---|---|---|---|
| m22, W 40 | 31 % | 35 % | 16 % | 100 % |
| m14, W 40 | 27 % | 30 % | 17 % | 100 % |
| m26, W 34 | 43 % | **71 %** | 54 % | 100 % |
| g1, W 34 | 46 % | **75 %** | 59 % | 100 % |
| model_5500, W 34 | 95 % | **79 %** | 68 % | 100 % |

- On the new wheel, most of the wheel's "time at the limit" sits in the top 10 % of its speed range.
- That is exactly where it adds the least propulsion.
- This is the precise target for the wheel part of the rule (section 6, fix B).

**2d. The stride trigger.** m22 starts its stride when it sees its wheels at about 36 rad/s. A 33-35 wheel never gets
there, so frozen m22 rolls at 3.9 m/s at W 34. Every working policy since (g1, m25-m27, model_5500) fixes this by
showing m22, or teaching the student, a "wheels flat out" cue.

**2e. Top-speed loss.** The friend measured 0.40 m/s at W 35 vs W 40, and the wheel's own share is 0.36 m/s (rim
speed 37.4 → 33.2 rad/s × 0.086 m). Our numbers agree: m22 6.90 at W 40 vs 6.47-6.55 for the best at W 34. This part
is the hardware, and every team has it.

## 3. The five open problems and what each is tied to

| # | problem | new with the wheel? | cause (measured) | tied to |
|---|---|---|---|---|
| P1 | wheel duty ≥ 95 % for 43-96 % of the dash | **yes** | 2b-2c: near-top losses | wheel limit W, wheel drive near the top, the teacher's wheel targets (model_5500 asks 41.7 rad/s for a 32.6 rad/s wheel, request / limit 1.16; `wheel_req.py`) |
| P2 | knee ≥ 95 % for 37-38 % of the dash (thigh 41-42 % at 20 ms) | **no** (m22: 36 % on the old wheel; m14 passed with 30.5 %) | the m15 → m22 stride rules. The rear knee hits its torque-speed limit mostly in SWING (m22: 67 % of swing, 9 % of stance push; `m22_true_use.py`). In m26's 5 → 6 m/s split, the rear knee asks for torque against a zero bound on 23 % of stance (Codex 243) | stride frequency and amplitude, delay (thigh at 20 ms) |
| P3 | slow launch: first leg lift ~1.0-1.2 s after the step; 3 → 6 m/s takes ~3.2 s | **no** (m22 and m14 lift at 1.0-1.2 s on the old wheel too; `launch.py`) | inherited from m22's gait. Slowest split 5 → 6 m/s: rear knee at its speed limit, front wheels give ~0 net push (Codex 243) | P2 (same knee limit), P1 (wheel push at launch) |
| P4 | low-speed tracking (model_5500: cmd 2 / 3 at W 28 → 1.54 / 2.17) | yes, in the friend's line only | the ×40/W teacher view: it settles at ≈ cmd × W/40 (T0 measured 1.39 / 2.10, predicted 1.40 / 2.10). Any wheel-speed-based view fails at cmd 3 (2.48 at W 33, 2.10 at W 28 for every ramp 0.60-0.95), because a wheel at its limit carries no body-speed information | the teacher's speed signal |
| P5 | stride lost below W 30 (m26) | yes | m26 trained only at 31.5-37.5 | solved by the friend's W 30-40 recipe (model_5500 strides to W 26) and by m27's spread |

Also seen, smaller:
- block-course failures went up in m27: 9-12 of 468 vs m26 @6000's 5 (`rank_any.py`);
- self-contacts appear at 0 ms in some arms.

## 4. What did not work today, and why (so we stop repeating it)

1. **Teacher tricks on the launch** (gl0/gl10/gl20): 0.2 s faster, but nose dip 6-6.5° and a narrower gap. The stride
   start only moved 0.25 s; m22 does not stride from a standstill.
2. **m27: launch reward plus BC-free launch window (λ 1000 elsewhere):** the launch did not move in 400 updates. Its
   speed at 1 s and 2 s was flat from update 25 on. It did fix P5.
3. **A wheel cap added afterwards on model_5500:**

   | arm | wheel duty | 100 m |
   |---|---|---|
   | model_5500 | 96 % | 17.27 s |
   | xc94 (cap 0.94) | 36 % | 17.69 s |
   | xc90 (cap 0.90) | 10 % | 17.91 s |

   Most of the cost is at launch: 6 m/s at 5.1-5.7 s vs 4.2-4.4 s. This is where the wheel still has headroom, and the
   cap takes it away. The knee stays at 35-36 %.
4. **A wheel target ceiling ≤ 35 rad/s:** kills the stride (2.7 m/s): the gait needs targets above the wheel speed.
5. **Teachers T1 / T2 / T3** (wheel-speed-based views, effort mapping, cap): T2 kills the stride below W 30. T1 and T3
   cannot fix cmd 3 tracking (section 3, P4).
6. **My own errors**, now corrected:
   - the motor-rule check averaged the stand before the command;
   - the first m27 lane only took leftover rows;
   - the flat check read the pre-reset pose.

   Each was caught by a smoke test or by Codex before it cost a training run, except m27's design, which Codex had
   warned could be drowned out by the copy loss.

## 5. Constraints we cannot change and decisions that are the team lead's

- No gain changes (deploy.yaml); everything in simulation; no speed loss budgeted; wheel gap never below the parent.
- **The motor rule and the wheel's top speed conflict physically** (2b). Running the wheel near 33-35 rad/s with any
  forward push is ≥ 95 % of the limit, by the motor's own curve. Meeting "< 35 % of the dash at ≥ 95 %" therefore means
  the wheel must spend most of the dash below ~0.9 W, or coasting near the top (zero drive), not pushing.
  - This doesn't make the rule wrong: a motor held at its limit heats.
  - It does mean the wheel part of the rule costs speed by design. The question is how little (fix B below).

## 6. Fix targets (each with its gate; one at a time)

**A. Teacher speed signal (P4, keeps P5 and the dash) — T4.**
- The gate for "show flat out" comes from a SPEED DEFICIT: command − calibrated m22 speed estimate.
- The estimate follows true speed to ~4.3 m/s (`vhat_calib.py`: bin std 0.10-0.34 m/s); the rim proxy saturates at
  2.6-2.8.
- T4a has g1's structure; T4b has the friend's ×40/W view, gated.
- Unit checks pass (`t4_check.py`): identity at command 0 and at W 40; same gate opening as g1 on the cmd-7 dash.
- Gate: dash no worse than model_5500, cmd 2-5 within ±5 % at W 33 and 28.
- **Result: section 7.**

**B. Near-top wheel governor (P1).**
- Cap the forward drive at α × limit only when the wheel speed is above an absolute threshold (29-31 rad/s).
- Full drive below that, so the launch keeps its push.
- No knowledge of W needed, so it can be deployed as is.
- Based on 2c, it should remove up to ~70-80 % of the saturated wheel time at a small traction cost.
- Gate: wheel duty < 35 % and 100 m within seed noise of the uncapped parent.
- **Result: section 7.**

**C. Knee and thigh duty (P2, pre-existing).**

Measured (`knee_split.py`, seed 0, dash window). For every model, the rear knee's time at ≥ 95 % is:
- 97 % in swing;
- 95-96 % driving, not braking;
- at a median knee speed of 11.4 rad/s, against the measured curve's zero-torque speed of 12.2 rad/s at the joint (the
  same for m22, m14, m26, model_5500 and the governed model_5500).

So the knee is "at its limit" because it moves at 94 % of its top speed in the swing. This is the same physics as the
wheel: a joint near its top speed has almost no torque left.

| model | rear knee at ≥ 95 % |
|---|---|
| m14 | 30.4 % (passes) |
| m22 | 36 % |
| m26 | 38 % |
| model_5500 | 37 % |

All of these are 1-3 points over the line, and the difference is how long the rear knee spends in fast swing.

- No wrapper fixes this. The swing is what saturates the rear knee.
- Target: less time with the rear knee above ~10.5 rad/s in swing. Options:
  - a slightly slower or smaller knee fold;
  - more thigh in the swing;
  - a per-joint duty cost keyed on knee speed in swing.
- Candidates:
  - (i) a per-joint duty cost in training (Codex 245);
  - (ii) the step-2/step-4 literature plan: the Hound torque terms, on the knee;
  - (iii) m14's gait features, which passed at 6.47 m/s on the old wheel.
- Needs a training run; to be planned after A and B are settled.

**D. Launch (P3).**
- Tied to C (knee limit in the 5 → 6 split) and B (wheel push at launch).
- No separate launch work until A-C settle. Two launch-only attempts failed today (section 4).

**E. Training.**
- Start from model_5500, with the friend's W recipe widened to 26-40.
- The best teacher from A, and the governor from B in the loop.
- Staged as in `plans/obj5_m28_plan.md` (reset-only W first, then the low tail, then mid-episode changes).
- The port is ready and smoke-tested (`patch_m28.py`).

## 7. Results (4 Dec ~06:05)

**7a. model_5500 full battery** (Mars, 12 seeds, `zero5_x5500f.json`, `rank_any.py`):

| | model_5500 | m26 @6000 | m27 @6300 |
|---|---|---|---|
| 100 m W 35 / 34 / 33 | **17.06 / 17.24 / 17.39** | 17.27 / 17.51 / 17.80 | 17.26 / 17.48 / 17.71 |
| peak W 35 / 34 / 33 | **6.625 / 6.557 / 6.499** | 6.545 / 6.470 / 6.374 | 6.536 / 6.462 / 6.372 |
| 100 m W 30 / 28 / 26 | **18.0 / 18.4 / 19.0** | cliff (34-36 s at 28 / 26, 3 seeds) | 18.6 / 19.5 / 21.3 |
| failures of 468 (all on 10 cm blocks) | 12 (3 self-contacts) | 5 (2) | 9 (0) |
| slope 15° up, W 34 | 2.92 | 2.90 | 2.99 |
| turn wz, W 34 | 0.51 | 0.49 | — |
| cmd 2 / 3 / 4 / 5, W 34 | **1.74 / 2.59 / 3.40** / 4.59 | 2.03 / 3.03 / 4.07 / 4.66 | 2.02 / 3.03 / 4.05 / 4.63 |
| min wheel gap, dash | 247 mm | 250 mm | 250 mm |

model_5500 is the fastest at every W and has no cliff. Its weaknesses are low-speed tracking (−13-15 % at cmd 2-4),
twice m26's block failures, and the wheel duty.

**7b. Teacher T4** (`t4_screen.log`; dash 2 seeds, tracking 1 seed):

| teacher | 100 m W 34 / 30 / 26 | cmd 2 / 3 / 4 / 5 at W 33 | cmd 2 / 3 / 4 / 5 at W 28 |
|---|---|---|---|
| g1 | 17.47 / — / ~19.6 | 2.04 / 3.08 / 4.19 / 4.52 | 2.18 / 3.32 / 3.89 / **3.95** |
| T4a (g1 structure, speed-deficit gate) | **17.29 / 18.06 / 18.93** | 2.04 / 2.93 / **3.58** / 4.58 | 1.85 / **2.17** / 3.24 / 4.23 |
| T4b (×40/W view, gated) | 17.34 / 18.11 / 19.06 | 2.04 / 2.84 / 3.46 / 4.45 | 2.18 / 2.10 / 3.09 / 4.11 |

- T4a matches model_5500's dash at every W, without knowing W, with 0 failures.
- Tracking at middle commands is not fixed. m22 regulates its speed from the wheel speed it is shown:
  - shown "flat out" at cmd 4, it eases off (T4a);
  - shown the plain slow wheel, it overshoots until the wheel caps it (g1: cmd 3 at W 28 = 3.32, cmd 5 at W 28 =
    3.95).
- → T5 (speed-consistent view, `t4teach.py` mode 2): show m22 the wheel speed it would see on its own 40 rad/s wheel
  at the estimated body speed. Unit-checked (identity at command 0, compiles). Screen running (`t5_screen.log`).
- T4a's wheel duty is 92.8 % and its knee 36.6 % (no cap).

**7b'. Teacher T5** (speed-consistent view, `t5_screen.log`):

| | 100 m W 34 / 30 / 26 | min gap | cmd 2 / 3 / 4 / 5 at W 33 | cmd 2 / 3 / 4 / 5 at W 28 |
|---|---|---|---|---|
| T5 | **17.15 / 17.89 / 18.74** | **308-309 mm** | 2.04 / 2.81 / 3.34 / 4.23 | 2.18 / 2.17 / 3.18 / 3.94 |

- T5 is the fastest teacher at every W, with the widest wheel gap measured today, and 0 failures.
- Its tracking at cmd 3-5 is worse than g1's.

**Conclusion on tracking (T0-T5, g1):** no wheel-view teacher on m22 tracks cmd 3-5 on a slower wheel.
- m22's speed regulation is calibrated to the push a 40 rad/s wheel gives.
- Whatever speed we show it, on a weaker wheel it produces less than it expects at middle commands.
- When it is shown a slower speed (g1), it overshoots instead, until the wheel caps it.
- The only policy that tracks cmd 2-5 at W 33-35 is **m26** (2.03 / 3.03 / 4.07 / 4.66 at W 34, 12 seeds). That
  tracking was learned in training (copy + RL on the new wheel), not given by a wrapper.

**7c. Near-top wheel governor** (`nlgov_screen.log`, model_5500 + `wcap.py` with wthr, W 34, 2 seeds):

| arm | wheel duty | knee | wheel > 35 rad/s | 100 m | 6 m/s reached |
|---|---|---|---|---|---|
| model_5500 | 95.6-96.3 % | 36.8-37.1 % | 15 % | 17.19-17.33 s | 4.18-4.44 s |
| cap 0.90 everywhere (xc90) | 9.6-9.9 % | 34.8-35.4 % | 4.5 % | 17.87-17.96 s | 5.46-5.66 s |
| **cap 0.90 only above 29 rad/s (xg90t29)** | **31.6-32.1 % (pass)** | 35.9-36.4 % | 5.3 % | **17.47-17.67 s** | 4.68-4.88 s |
| cap 0.90 only above 31 rad/s | 38.4-39.1 % | 36.5-36.7 % | 7-8 % | 17.42-17.46 s | — |
| cap 0.85 only above 29 rad/s | 29.2-30.3 % | 35.6-36.2 % | 2.8 % | 17.63-17.69 s | 4.80-5.00 s |
| m26 @6050 + cap 0.90 above 29 rad/s | 16.9-17.5 % (pass) | 37.5-37.9 % | 7.4 % | 17.57-17.73 s (m26: 17.48-17.60) | 4.58-4.88 s |

- Governing only near the top halves the cost of the plain cap: −0.31 s vs −0.65 s on 100 m.
- It passes the wheel part of the rule and cuts the time above 35 rad/s from 15 % to 5 %.
- As a frozen wrapper it costs 0.3 s. Training with it in the loop (fix E) is where the legs can take over that push.
- The knee stays at 35.6-36.4 %, so fix C is still needed.

**7d. T5 + near-top governor (0.90 above 29 rad/s)** (`t5gov_screen.log`) — **UNSAFE as a frozen wrapper.**

| W | 100 m | self-contact |
|---|---|---|
| 34 | 17.75 s | yes, 2 of 2 seeds |
| 30 | 18.27 s | yes, 2 of 2 seeds |
| 26 | 18.74 s | no (the governor never acts below 29 rad/s) |

- The contact is the rear calf against its own hip, for ~90 physics steps per dash: RL on seed 0, RR on seed 1
  (`metrics.json`).
- Wheel duty 32-33 % (passes), but the knee is 39.1-39.5 % and the thigh 27.5-27.8 %.
- T5 alone: knee 38.8 %, thigh 27.2 %, wheel 97.1 %.
- With the wheel push capped, T5's legs work harder and the rear calf folds into the hip.
- The same governor on model_5500 (2 seeds) and on m26 (2 seeds) gave no self-contacts.
- Gentler governors on T5 (`t5gov2_screen.log`, W 34, 2 seeds each): every one self-contacts and costs time.

  | limiter on T5 | self-contact | pitch peak | 100 m | wheel duty |
  |---|---|---|---|---|
  | 0.94 above 29 | 1 of 2 | — | 17.51-17.91 s | 54 % |
  | 0.90 above 31 | 1 of 2 | ±4.0-7.0° | 17.46-17.82 s | 39-41 % |
  | 0.94 above 31 | 2 of 2 | — | — | 60-62 % |
  | T5 alone | 0 of 2 | +3.7 / +3.9° | 17.12-17.18 s | 97 % |

  - Every limiter's pitch peak reaches ±6-7°, against +3.7 / +3.9° for T5 alone.
  - **Conclusion: on T5, any wheel limit as a frozen wrapper breaks the gait.**
  - The wheel part of the rule has to be learned in training, where the student can adapt its legs, not imposed on
    the teacher.

## 8. Recommended plan: one run that combines what each piece is good at

What each piece does best (all measured above):

| piece | best at | weak at |
|---|---|---|
| m26 @6000 | tracking cmd 2-4 within ±2 %, cmd 5 4.66 (−7 %, corrected by Codex 246); fewest block failures (5 / 468) | slow wheel < 30 (cliff), launch, wheel / knee duty |
| T5 teacher (m22 + speed-consistent view) | dash at every W (17.15 / 17.89 / 18.74 s), widest gap, W not needed | tracking cmd 3-5 |
| near-top wheel governor | wheel duty passes (17-32 %), wheel > 35 rad/s 15 % → 5 % | ~0.1-0.3 s as a frozen wrapper |
| friend's W recipe (ported, `patch_m28.py`) | no cliff down to W 26 | — |
| knee governor (Nov `gov7` / `gov9`, 30 Nov record) | knee 31-33 % at ~0.02 m/s per knee point | 30 ms delay, rear-wheel strikes in swing (as a wrapper) |

**m29 = start from m26 @6000, and:**
1. **Command split, using the existing TrackBC switch `XT_D2_P_CX`.**
   - Straight flat or climbing rows with command ≥ 5.5 m/s copy **T5 + near-top governor**: the dash, the launch from
     standstill, the stride at low W.
   - Rows below 5.5 keep m26's own actions, so its tracking stays.
   - T5 needs no W, so it is a plain teacher jit (no new label code).
2. **Wheel limit:** the friend's distribution, ported: 50 % in 33-35, 50 % in 26-40, the low end ramped from 30 to 26.
   - Stage 1 draws W at reset only.
   - Mid-episode W changes come in a later stage (Codex 245).
3. **Knee:** not in m29's first stage.
   - First price a knee governor on the T5 teacher on the laptop: how much speed per knee point.
   - The 30 Nov notes say the robust way is a trainer-side knee-request bound, like our wheel bound `_e_wheel_bounds`.
   - We need only 2-3 points (37-38 → < 35 %).
4. **Gates (paired seeds, vs m26 @6000):**
   - 100 m at W 33-35 better;
   - no cliff to W 26;
   - cmd 2-5 within ±5 % at W 33-35;
   - wheel duty < 35 %;
   - block failures ≤ m26's;
   - wheel gap ≥ m26's;
   - launch dip ≤ 3-4°.

**Decisions that are the team lead's:**
- (a) the command split (tracking from m26 below 5.5, dash from T5 above);
- (b) whether the knee rule comes in m29 or the next stage;
- (c) the wheel rule's ~0.1-0.3 s cost.

The cost in (c) is physics: a slower wheel pushing near its top speed is always at ≥ 95 %.

**Not recommended any more:**
- launch-only work (two failed today);
- wheel-speed-based teacher views (T1-T3);
- model_5500 as the start point (tracking −13-15 %, 12 block failures).

model_5500's real contribution is the W recipe, now ported.

**Revision after 7d:** the m29 teacher is T5 ALONE. Every wheel limiter on T5 self-contacts, so the wheel part of the
rule moves into training: a near-top bound on the student's own wheel requests, phased in slowly. This needs a smoke
test.

## 9. Codex 246 cross-check (4 Dec ~06:15, `collab/246_codex_reply.md`)

**Confirmed from the files:**
- the baselines;
- the wheel-loss table;
- 70.6 / 74.5 / 78.5 % of saturated wheel ticks at ≥ 0.9 W;
- the knee saturation: 97 % in swing at 11.4 rad/s;
- m14 passing at W 40;
- the T4 / T5 / governor tables;
- T5 + cap rejected.

**Corrections and scope:**
- m26 does NOT track cmd 5 within ±5 %: 4.66 at W 34 (12 seeds).
- No screened teacher tracks cmd 3-5 at both W 33 and 28 (1 seed per tracking cell). The "m22 is calibrated to the
  40-wheel push" mechanism is an inference, not tested.
- The hardware-only share of the speed loss (0.36 m/s) is arithmetic; our comparison changes both policy and W.
- T5's speed calibration pooled m26 W 34 twice and covers 0 ms dashes only (no steady commands, slopes or delays).
- Judge parity is not verified: does the judge count a request against a zero-torque bound the same way? What are its
  braking curve, command profile and scoring window?
- At 20 ms the worst THIGH is 40.6-41.3 % (m26 @6050): the rule must be gated per joint at every delay.

**For m29:**
- `XT_D2_P_CX=5.5` means strictly > 5.5. Test 5.49 / 5.50 / 5.51 and crossings both ways.
- Keep `XT_D2_LAUNCH_W=-1`.
- Set the hold weights explicitly (`XT_D2_WFREE` is 0.2).
- Clear `XT_W8_TEACH` (plain T5 jit) and `XT_W8_CHG` (reset only).
- Keep `XT_W5_SCHED` valid so the W8 reset event registers.
- The stock m28 launcher starts from model_5500 and turns these on, so it needs a separate m29 setup.

**Knee:**
- First, as a measurement, price a rear-only, swing-gated knee request reduction on T5.
- For training, use per-leg contact plus |knee speed| > ~10.5 rad/s as the gate for a swing cost or a label clamp
  with a student hinge.
- The Nov 0.02 m/s-per-point figure came from another gait, so don't rely on it.

## 10. No command threshold: teacher T6 (4 Dec ~06:35, `t6_screen.log`)

Team lead: "not really a huge fan of these hard thresholds". The 5.5 m/s teacher split would teach one gait above and
another below, with a seam at the crossing.

**T6** = T5 + continuous speed feedback on the command m22 is shown:

    c' = clamp(c + k (c − calib(v_hat)), 0, 7)

- c' is applied on every command frame; the gate and the wheel view use the true command.
- Checks (`t6_check.py`): identical to T5 at k = 0 (0.0 on logged inputs) and to m22 at command 0; compiles.

**Tracking** (mean speed on a steady command, 2 seeds):

| cmd | T6 k = 2, W 33 | T6 k = 2, W 28 | T6 k = 1, W 33 / 28 | m26 @6000, W 33 | m26 @6000, W 28 | T5, W 33 / 28 |
|---|---|---|---|---|---|---|
| 2 | 2.09 | 2.18 | 2.08 / 2.18 | 2.03 | 2.17 | 2.04 / 2.18 |
| 3 | 2.98 | 3.12 | 2.92 / 2.99 | 3.09 | 3.31 | 2.81 / 2.17 |
| 4 | 3.79 | 3.86 | 3.62 / 3.82 | 4.12 (W 33, 12 seeds) | — | 3.34 / 3.18 |
| 5 | 4.66 | 4.86 | 4.61 / 4.70 | 4.64 (W 33, 12 seeds) | — | 4.23 / 3.94 |
| 6 | 5.52 | 5.57 | 5.60 / 5.54 | 5.52 | **3.35** (no stride) | 5.61 / 5.31 |

The cmd 6 cell averages t = 4-8 s, so every arm includes some acceleration there: compare arms only.

**Dash:**

| | W 34 | W 30 | W 26 |
|---|---|---|---|
| T6 k = 1 and k = 2 (identical; at cmd 7 the shown command is clipped at 7) | 17.14 s | 17.89 s | 18.75 s |
| T5 | 17.15 s | 17.89 s | 18.74 s |

0 failures, wheel gap 304-308 mm.

**Reading:**
- T6 k = 2 is one teacher for every speed. It keeps T5's dash.
- Tracking: within ±4 % at cmd 3 and within 3-4 % at cmd 4-5 on W 28. At W 33 it is short by 5 % at cmd 4 and 7 % at
  cmd 5; m26 has the same 4.66 at cmd 5.
- It is better than m26 at W 28 (m26 overshoots cmd 3 by 10 % and loses the stride at cmd 6).
- Still off: cmd 2 at W 28 is +9 % (every teacher and m26 alike).

**→ m29 teacher: T6 k = 2 on ALL straight flat and slope rows. The 5.5 split is dropped.**
- The wheel bound in training is to be relative to each episode's W (privileged, ~0.9 W), not a fixed 29 rad/s.
- The knee is priced separately.


## 11. m29 stage 1 result and the rear-knee fold (4 Dec ~07:30-09:45)

### 11a. m29 stage 1: rejected

Settings:
- from m26 @6000;
- T6 k = 2 on straight flat and climbing rows;
- W at reset 50 % 33-35, 50 % 26-40;
- no wheel bound;
- 400 updates.

Results from zero5, 12 seeds, measured curve plus mirrored braking:

| | fails W 33-35 | self-contacts | blocks | 100 m W 35/34/33 | peak W 34 | 100 m W 30/28/26 | gap |
|---|---|---|---|---|---|---|---|
| m26 @6000 | 5 | 2 | 5 | 17.27 / 17.51 / 17.80 | 6.470 | 19.2 / 34.8 / - | 250 |
| m29 @6200 | 92 | 87 | 9 | 17.23 / 17.44 / 17.74 | 6.615 | 18.4 / 19.3 / 20.8 | 254 |
| m29 @6399 | 83 | 78 | 7 | 17.20 / 17.54 / 17.80 | 6.578 | 18.5 / 19.2 / 23.0 | 266 |

- Self-contacts appear in 9-12 / 12 runs of the dash and the push at every W from 28 to 35.
- Tracking at W 33-35: cmd 4 gives 3.78-3.90 (m26 4.02-4.12). At W 28, cmd 6 gives 5.33-5.44 (m26 3.35).
- Motor rule on m29: knee 38 %, wheel 94 %.

### 11b. Cause: the rear knee passes its no-load speed under mirrored braking

Measured with `fold_event.py` on the physics-rate log:
- Every model's rear knee flexion peaks at -11.9 rad/s. The knee's no-load speed is 12.165 rad/s.
- At -11.9 rad/s only 3.6 N.m of braking torque remains (4.7 % of the plateau); at 11 rad/s it is 20 %.
- In m29, and in T6, the knee sometimes passes 12.17 rad/s. Mirrored braking then gives 0 N.m in both directions.
- The policy asks for up to +119 N.m to stop the fold and gets 0 for about 60 ms.
- The thigh is driven forward. The calf folds to -16.9 rad/s and reaches the -2.80 stop.
- Pair: `RL/RR_calf_collision3 | RL/RR_hip_collision`. The thigh is then whipped to 16.5 rad/s.

Control test: the same checkpoint and seeds with plateau braking give 0 self-contacts, and the thigh stays at 10.7 rad/s.

Correction to my first reading: training does use mirrored braking. `XT_M2_MIRROR=0.75` puts it on 75 % of envs for m26 and m29.

What training lacks:
- a cost on knee flexion speed (`_m2_knee` costs extension above 11 rad/s only);
- an episode end on own calf-hip contact (`b1_contact` covers cross-leg contact only).

Training does generate the contact and does detect it (`mars_pose_test.py`):
- the m29 task scene is compiled as in training;
- RL calf at -2.90 / -2.88 gives the contact at -8.9 / -4.7 mm, in both CPU MuJoCo and mujoco_warp;
- sensor `self_contact_RL_hip_link` fires.

The only consequence in training is the small `limb_contact` cost.

### 11c. Source: the teacher

Self-contacts in 12-seed screens, dash plus push at W 34 / 33, 48 runs each:

| T6 | T5 | g1 | m26 | model_5500 |
|---|---|---|---|---|
| 11 | 4 | 0 | 0 | 0 |

- The fold comes with the m22 sprint gait that the T5 / T6 wheel view unlocks.
- T6's command feedback roughly triples it.
- m29 copied it (BC lambda 1000) and made it nearly every run.
- My earlier T6 screen used 2 seeds per W and missed it.

### 11d. X6 = model_5500 + T6's command feedback only (`x6teach.py`; no wheel view, no threshold)

Self-contacts: 0 in 264 runs per k (dash, push, W 26-34, cmd 2-6).

Full battery for k = 3 (`x6k3b`, W 35 / 34 / 33, 12 seeds):
- 6 failures, all in blocks10 (m26 5, model_5500 12);
- 100 m 17.05 / 17.20 / 17.38 s, about 0.3 s faster than m26;
- 20 ms dash 18.03 s (m26 18.19);
- push 17.91 s (m26 18.67);
- turn 2.78 (m26 2.59);
- 15 deg slope 2.92 (2.90);
- 25 deg slope 1.57 (1.62);
- uneven 22.2 s (m26 18.7). The feedback misreads speed there. Uneven rows are not labelled by the teacher.

Low W, dash at W 30 / 28 / 26: 17.98 / 18.46 / 18.95 s (m27 18.6 / 19.5 / 21.3).

Tracking, cmd 2-6:

| | W 34 | W 28 |
|---|---|---|
| X6 k = 2 | 1.95 / 2.78 / 3.93 / 4.86 / 5.64 | 1.89 / 2.76 / 4.21 / 5.03 / 5.57 |
| X6 k = 3 | 1.98 / 2.84 / 3.99 / 4.86 / 5.57 | 1.93 / 2.92 / 4.30 / 5.06 / 5.57 |
| m26 | 2.03 / 3.03 / 4.07 / 4.66 / (W 33) 5.52 | cmd 6: 3.35 |

Wheel duty is about 96 %, as for model_5500, so it fails the motor rule. That is for stage 2.

### 11e. Proposed m30 (Codex 247 / 248 agree; awaiting the team lead's go)

- Start from m26 @6000 (resume, parent and anchor). Use the same W at reset as m29, the same f112 turns and the same holds.
- Teacher on straight flat and climbing rows: X6 k = 3 instead of T6.
- Own calf-hip: port the C1 latched sensors (`{leg}_calf_collision[123]` vs `{leg}_hip_collision`) as an episode end. The existing -100 failure cost charges once on B1 or C1.
- Knee flexion hinge, mirroring `_m2_knee` on the flexion side, at the knee's own no-load speed (12.165 x the per-env speed scale):
  - -0.25 x sum of clip((flexion speed - v_nl) / 1, 0, 2)^2 over all four calves;
  - not gated on the command;
  - the extension term is kept.
  - It is not a cost on the remaining torque fraction, which is about 5 % on every normal stride (11b).
  - No m26 or model_5500 physics trace crosses it (Codex 248 checked seeds 0-2).
- Decision at +100 updates, matched mirrored seeds:
  - 0 own-pair events across all attempts;
  - completion and dash time not worse than m26;
  - cmd 3-6 tracking with a tolerance per cell declared in advance;
  - a measurable gain at W 28.
  - If the copy of the new gait stalls, branch from model_5500 with the same labels and m26 holds.
- The wheel bound (motor rule) stays deferred to stage 2.


## 12. Night of 4 Dec: what was found and fixed (autopilot; Codex 249 / 250)

All numbers are measured. They come from 12-seed Mars batteries (zero5, measured leg curve + mirrored braking) or from
laptop physics-rate logs (`rt_rules.py`). Log: `collab/AUTOPILOT_LOG.md`.

### 12a. m30 (stage 1) final: fast and fold-free, but it breaks the gap rule and the motor rules

m30 @6399 against m26 @6000:

| | m26 @6000 | m30 @6399 |
|---|---|---|
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 s | 17.03 / 17.18 / 17.40 s |
| peak, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.655 / 6.590 / 6.513 |
| 100 m, W 30 / 28 / 26 | loses the stride at W 28 | 18.2 / 18.8 / 20.1 s |
| failures | 5 | 5 (blocks only) |
| minimum dash gap, W 34 / 33 | 291 / 285 mm | 270 / 274 mm |
| minimum gap on blocks, W 33 | 213 mm | 156 mm |

- Self-contacts: 0 on the flat dash, the push and the brake at 0-20 ms.
- Motor rules: knee about 37.5 %, wheel about 93 %. Both fail.
- Package: `runs/m30_6399.zip`.

### 12b. Where the fold comes from in training

A diagnostic run of 30 updates from m30 @6399 recorded 78 calf-hip hits. Hits per 10k steps:

| condition | hits per 10k steps |
|---|---|
| mirrored braking | 0.31 |
| plateau braking | 0.05 |
| lag 0 / 5 ms | 0.12 / 0.09 |
| lag 10-30 ms | 0.23-0.33 |
| payload | 0.32 |
| slopes | 0.42 |
| command >= 6 m/s | 0.41 |

95 % of hits came on mirrored-braking environments.

What the evaluator shows at 30 ms delay:
- self-contacts: m26 8 / 12 runs, X6 3 / 12;
- the pair is the FRONT-left calf against its own hip, by the same mechanism as the rear fold.

### 12c. Motor rules: mechanism, and what passes

- **Rear knee duty is about 37 % in every model.** 30 of those points are the knee DRIVING at 11-12.2 rad/s in swing,
  where the measured curve leaves 0-15 N.m. Formulas were verified against the evaluator logs.
- **Capping knee drive through the position target is costly.** Inside the 20 ms step the PD request decays as the knee
  moves:
  - cheapest pass (cap above 11.9 rad/s): +0.2 s / 100 m;
  - a cap active at all speeds: -0.66 m/s peak.
- **Codex's earlier-return trim is cheaper.** It adds +0.10 rad to the rear-knee target during fast, late flexion.
  Reproduced on the laptop: knee 33.8-34.0 % at 17.64 s.
- **Wheel cap 0.90 x L(w) above 27 rad/s** brings wheel duty from about 96 % to 22-27 %.
- **The caps cost wheel gap.** They shift the rear legs' working range forward by about 0.05 rad, and the minimum gap drops
  about 10 mm. **Fix:** move the rear thighs back +0.03 rad. That restores 294-299 mm at no extra speed cost.

**rt03** = X6 k3 + wheel cap 0.90 above 27 + knee trim 0.10 + rear thighs +0.03:

| W | knee | wheel | thigh |
|---|---|---|---|
| 35 | 34.4-34.6 % | 24 % | 21 % |
| 34 | 33.7-34.5 % | 24-25 % | 21 % |
| 33 | 33.6-33.7 % | 26-27 % | 20 % |

All motors pass at W 35-33. Rule checks are at 0 ms. Under 10-20 ms delay some motors exceed 35 %; the team lead accepted
limit hits under delay on 28 Nov.

rt03's 12-seed battery:

| | m26 | rt03 |
|---|---|---|
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 s | 17.47 / 17.68 / 17.90 s |
| peak, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.49 / 6.42 / 6.33 |
| 100 m, W 30 / 28 / 26 | loses the stride at W 28 | 18.6 / 19.0 / 19.2 s |
| push | 18.67 s | 18.30 s |
| failures | 5 | 9 (blocks only) |

- **Gap:** at or above m26's minimum in every cell except blocks at W 33 (196 vs 213 mm), with -1 mm on the dash at W 34
  and -1.5 mm on the push at W 33.
- **Price of the motor rules:** about 0.1-0.2 s / 100 m and 0.05 m/s peak against m26, which does not meet the rules, and
  about 0.5 s against the uncapped m30 / X6.

### 12d. m31 (stage 2), launched during the night

- Start: m26 @6000.
- Teacher: rt03 on straight flat and climbing rows.
- Wheel-gap floor per action delay, at rt03's minima: 288 / 279 / 254 / 210 mm at 0 / 10 / 20 / 30 ms; 218 mm on
  push-recovery rows.
- C1 calf-hip termination and the flexion hinge are kept from m30.
- 400 updates.

Decision gates:
- motor rules on the student below 35 % at W 33-35;
- 0 own-pair contacts at 0-20 ms;
- gap at least rt03's minimum per cell;
- dash, push, W 28 and tracking against m26 and m30.

Results: see 12e, written when they are in.


### 12e. Stage-2 runs during the night (m31 -> m34). Each one was stopped at its +100 gate, or kept.

| run | change | +100 result (12 seeds) | decision |
|---|---|---|---|
| m31 | from m26, teacher rt03, gap floors | dash gap min 237 / 233 mm; laptop wheel 31-37 %, fails at W33 | stopped |
| m32 | + held rows carry the same corrections (`patch_m32`) | W34 gap 284-298 on all seeds; W33 one seed 236; wheel 32-39 % | stopped at 6134 |
| m33 | + one-sided wheel hinge (W-relative, 0.88) | wheel 17-18 %, but the W28 dash collapsed (36.5 s); dips 237-242 | rejected |
| m34 | resume m32 @6100; teacher rt3x; hinge only for W >= 31 (0.90); front-knee cost | see below | kept |

What each run showed:

- **m31: the student blends the teacher with the parent.** The trainer's own s3c comment says it: "the actor does not
  observe flat, unloaded". The student settles at a mix of rt03 and the m26 hold targets, so the teacher's small
  corrections get diluted.
- **m32: the held-row corrections fix most of that blend.** The rare dips that remain have one mechanism, found with
  `dip_actions.py` and `front_ext_scan.py` over 188 logs. A FRONT knee extends past its no-load speed and flies open to
  its straight stop while the thigh is swung back. On the student's own observations the teacher commands the same thing,
  so this is a state problem, not a label problem.
- **m33: a wheel bound tied to each run's W starves the low-W stride.** At W 28 it acts from 22 rad/s.
- **rt3x** = rt03 + front-knee early-flexion trim 0.08 (Codex 253 formula, `kfront.py`) + rear-knee trim 0.12. All
  motors pass at W 33-35; gap 293-301 mm. On the m32 dip seed, the same trim takes the gap from 236 to 291 mm.

**m34 @6200** (resume m32 @6100, 100 updates):
- Motor rules, laptop, 0 ms, W 33-35, every motor passes:
  - knee 33.3-34.3 %;
  - wheel 20.2-26.5 %, now at the teacher's level.
- Mars, 12 seeds:
  - 0 self-contacts in 180 runs;
  - dash gap min 289.0 / 280.8 mm at W 34 / 33 (m26 291.2 / 285.3); no deep dips;
  - push gap min 227.5 / 218.8 mm (m26 223.1 / 227.8);
  - 100 m 17.90 / 18.15 s (m26 17.52 / 17.80);
  - W28 dash 20.6 s, so the stride is kept.

The final m34 checkpoints and the full battery come in 12f.


### 12f. m34 final (@6399): full battery (12 seeds, `zero5_m34_6399.json`) + laptop motor rules (seeds 1-3)

**Motor rules.** At 0 ms, W 33-35, 9 of 9 runs pass:

| | m34 @6399 |
|---|---|
| knee | 33.2-34.4 % |
| wheel | 19.9-28.7 % |
| thigh | 17-18 % |
| wheels above 35 rad/s | 1.5 / 4-5 / 12-13 % at W 33 / 34 / 35 |

**Speed and stability** (m26 @6000 / m30 @6399 / m34 @6399):

| | m26 @6000 | m30 @6399 | m34 @6399 |
|---|---|---|---|
| 100 m, W 35 / 34 / 33 | 17.27 / 17.51 / 17.80 | 17.03 / 17.18 / 17.40 | 17.65 / 17.85 / 18.08 |
| peak, W 35 / 34 / 33 | 6.545 / 6.470 / 6.374 | 6.655 / 6.590 / 6.513 | 6.390 / 6.325 / 6.259 |
| 100 m, W 30 / 28 / 26 | stride lost at W 28 | 18.2 / 18.8 / 20.1 | 19.0 / 19.9 / 22.6 |
| failures (all on blocks) | 5 | 5 | 9 (3 self-contacts) |
| 20 ms dash | 18.19 | 17.88 | 19.15 |
| push | 18.67 | 18.34 | 18.79 |
| slope 15 deg | 2.90 | 2.76 | 2.62 |
| slope 25 deg | 1.62 | 1.58 | 1.57 |
| uneven | 18.74 | 19.25 | 19.45 |
| tracking at W 34, cmd 2-6 | 2.03 / 3.03 / 4.07 / 4.66 / - | 2.00 / 2.88 / 4.01 / 4.70 / 5.57 | 2.00 / 2.88 / 4.03 / 4.75 / 5.60 |
| motor rules | FAIL | FAIL | PASS |

**Minimum wheel gap, m34 against m26 (mm):**

| cell | W 35 | W 34 | W 33 |
|---|---|---|---|
| dash | 286.7 vs 271.3, ok | 285.3 vs 291.2, **-6** | 286.6 vs 285.3, ok |
| 20 ms dash | 258-265 vs 250-254, ok | ok | ok |
| push | 220.3 vs 219.5, ok | 227.1 vs 223.1, ok | 216.5 vs 227.8, **-11** |
| blocks | 185.0 vs 201.3, **-16** | 201.5 vs 160.5, ok | 165.1 vs 213.3, **-48** |
| brake | ok | ok | 281.7 vs 288.8, **-7** |

=> m34 is the only model that meets the motor rules, with no folds on the flat cells and the gap at m26's level on flat
ground (W 34 is -6 mm). Its costs:
- 0.3-0.4 s / 100 m and 0.13-0.16 m/s peak against m26;
- 15 deg slope -10 %;
- 20 ms dash +1 s;
- blocks: 9 failures, and the W 33 gap is -48 mm.

These trade-offs, and whether the gap rule allows per-cell exceptions, are the team lead's call.


## 13. Blocks and slopes + the proportional shake rule (4 Dec ~13:00-14:00; Codex 254 / 255)

### 13a. Why rough ground is slow: the quiet-ground rule
Every model since m17a carries the qcalm rule, which was distilled into the policy: when the shake Q (largest
|roll rate| + |pitch rate| over the 6 stored frames) passes about 1.1-2.0 rad/s, the robot behaves as if commanded
about 3.5 m/s. Normal shake on flat ground rises with speed (`qref_vhat.py`, teacher family, p95): at most 1.0 below
2.5 m/s, 1.3-1.4 at 3.5-4, 2.5-2.7 at 4.5-5, and 3.1-3.3 above 5.5. A fixed trigger therefore fires on mild rough
ground, where m34 reaches 2.88 m/s on 4 cm uneven at command 7.

Hiding the shake from the policy does not release the cap (`qprop.py`: 4 cm uneven 2.88 -> 2.97), because the cap is
learned from other cues as well. A drop that ignores speed kills the sprint (dash 5.05 m/s).

### 13b. The team lead's rule, speed-aware (`x6qteach.py`, X6Q)
`c' = min(cs, max(2, cs - kq * max(0, Q - Qref(v))))`

- cs is X6's command after its feedback and saturation. Applying the drop before X6 would let the feedback push it
  straight back up.
- v is the same calibrated estimator speed X6 uses.
- The rule acts only where the raw command is above 3.
- Calm ground means no change; the drop grows with the shake above normal.
- kq 0 equals rt3s35 exactly.

### 13c. Teacher screens (Mars, seeds 0-11 paired, measured curve + mirrored braking)

| | m26 | m34 @6399 | rt3s35 (kq 0) | rt3q05 | **rt3q10** |
|---|---|---|---|---|---|
| blocks 10 cm, fails W 35 / 34 / 33 | 0/4/1 | 2/4/3 | 0/3/5 | 2/3/3 | **1/0/1** |
| blocks 10 cm, time (s) | 49.0/49.7/49.9 | 49.4/49.5/50.0 | 49.2/49.9/50.6 | 48.0/48.7/49.9 | 46.8/48.4/49.0 |
| 100 m dash (s), W 35 / 34 / 33 | 17.3/17.5/17.8 | 17.7/17.8/18.1 | 17.5/17.8/18.0 | 17.5/17.8/18.0 | 17.5/17.7/18.0 |
| uneven 2 / 4 / 6 cm, cmd 7 (m/s) | 4.49/2.74/2.43 | 4.81/2.88/2.48 | 4.94/3.90/2.74 | 4.94/3.93/2.77 | 4.93/3.94/2.88 |
| blocks 5 cm, cmd 7 (m/s) | 2.53 | 2.56 | 2.98 | 3.07 | 3.22 |
| slope 15 / 25 deg uphill | 2.90/1.62 | 2.62/1.57 | 3.66/2.10 | 3.66/2.10 | 3.66/2.10 |
| 10 kg on 4 cm uneven (m/s / min gap) | 2.82/316 | 2.85/312 | 3.21/247 | 3.23/238 | 3.22/275 |
| uneven 4 cm cmd 4 / 5, blocks 5 cm cmd 5 | - | 3.47/3.59/3.36 | 3.60/3.91/2.96 | - | 3.59/3.97/3.26 |

Payload on flat (pl10 / pl10f / pl10s): rt3s35 4.98 / 4.89 / 4.90 against m34 4.90 / 4.76 / 4.66. The 20 ms dash
takes 19.0 s (m34 19.1); W 28 dash0 19.1 s (m34 19.9). Every cell has 0 failures except 10 cm blocks.

=> rt3q10 is the m35 teacher. On 10 cm blocks it falls 2/36 times where m34 falls 9/36, and it finishes faster. Flat
speed is unchanged. The one cell where it is slower is 5 cm blocks at command 5: -3 % against m34.

### 13d. Training terrain, measured (`mars_terrain_probe2.py` on the m34 scene)
The scene has 20 rows x 5 columns of 24 m tiles:
- obstacles: boxes and pits, +-(2 + 0.5 r) cm;
- flat;
- random_rough: noise of about +-0.25 r cm;
- a15_uneven: the payload course, with 6 / 12 / 20 cm bumps by row band;
- d2_slope.

Mild rows that could be admitted: random_rough <= 9 (+-2.3 cm) and obstacles <= 8 (+-5 cm). The a15 tiles cannot be
admitted.

### 13e. m35 code (`patch_m35.py`, `patch_m35b.py`, `m35_setup.sh`)
- The env publishes a class for each robot, from the tile it is on now: a slope bit and a mild bit, both only for an
  unloaded robot outside a push-recovery window.
- The copy stage records the class for each transition, with the masked-anchor timing.
- Climb rows = slope tile AND the least nose-up tilt over the 6 frames above 0.17 AND command above 2.5.
- Mild rows = the mild bit AND command above 3.
- Everything else stays as in m34: W9 (W >= 31), C1, both knee hinges, the gap floors, HOLDFIX, and payload / severe
  rough / steering held to m26.
- Resume m34 @6399 with rt3q10 as teacher.
- Checks done: the patch chain reproduces the live m34 sources byte for byte; teacher parity between the Mars GPU and
  the laptop CPU is 3.8e-6; the anchors are verified.
