# m28 plan — keep model_5500's low-wheel stride, fix its tracking and wheel duty (objective 5)

4 Dec 2026, ~05:45. Status: **plan only, awaiting the team lead's go.** Numbers are from the files named; laptop
evaluator, measured leg curve, mirrored braking, wheel limit W via damping.

## 1. What model_5500 is

Team lead's friend's run **ww1 @5500** ("training one policy for any wheel top speed from 30 to 40 rad/s").

Teacher:
- m22 @5342, shown the wheel speeds ×40/W, with W privileged.
- The scaling is applied only in the teacher's label pipeline.

Training:
- W randomised per env at reset: half 34-36, half 30-40.
- 30 % of envs get a new W every 2-6 s.
- The range is ramped in over 150 updates.
- Otherwise m22's recipe: λ 1000, LR 2e-5.

Its training state matches m26 (same action std, curriculum and terrain counts), so it's our lineage and resumable in
our stage (actor and critic shapes identical, `collab/obj5/x5500_compat.py`).

## 2. Measured (W 34 unless noted, 3 seeds; `collab/obj5/z5_partial.py`, `x5500_rules.log`, `wcap_screen.log`)

| | model_5500 | m26 @6000 |
|---|---|---|
| dash peak / 100 m, W 34 | **6.55 / 17.27 s** | 6.48 / 17.51 s |
| dash, W 30 / 28 / 26 (peak / 100 m) | **6.27 / 18.01, 6.13 / 18.41, 5.94 / 18.95** | 6.08 / 19.24, 3.02 / 34.8 (rolling only), 2.91 / 36.0 |
| time to 6 m/s / 20 m | **4.18-4.44 s / 4.72-4.86 s** | 4.46-4.66 s / 4.86-4.98 s |
| first leg lift | 0.96-1.08 s | 1.00-1.20 s |
| steady cmd 2 / 3 at W 33 | **1.71 / 2.53 (−15 %)** | 2.03 / 3.09 |
| steady cmd 2 / 3 at W 28 | **1.54 / 2.17 (−23-28 %)** | 2.17 / 3.31 (+9-10 %) |
| wheel torque ≥ 95 % of limit (dash window) | **95.6-96.3 %** | 43-46 % (m26 @6050) |
| any wheel > 35 rad/s (dash window) | 15.1-15.5 % | 10.7-11.5 % |
| worst thigh / knee at ≥ 95 % (dash window) | 23-24 % / **36.8-37.1 %** | 25-26 % / **37.5-38.2 %** |

Correction (Codex 245): the first `rt_rules.py` averaged the whole log, including the ~1.1 s stand before the
command. It now scores the dash only (command step → 100 m), and the numbers above use it. With that window the
**knee also fails** (36.8-38.2 %) in g1, m26 and model_5500. At 20 ms the worst thigh is 40.6-42.3 % (g1 / m26).
| falls / self-contacts (15 dash runs) | 0 | 0 |

## 3. Why its two flaws happen: both come from the teacher's ×40/W view

1. **Low-speed tracking.** The teacher reads every wheel speed ×40/W, also at low speed, so it believes it is going
   40/W faster than it is and settles at about cmd × W/40:

   | | cmd 2, W 33 | cmd 3, W 33 | cmd 2, W 28 | cmd 3, W 28 |
   |---|---|---|---|---|
   | predicted cmd × W/40 | 1.65 | 2.48 | 1.40 | 2.10 |
   | measured | 1.71 | 2.53 | 1.54 | 2.17 |

   The friend's own write-up lists this ("the low-speed teacher view is slightly wrong"; ramped view `wheelobs_ramp.py`
   not yet tested).

2. **Wheel duty.** The teacher's wheel targets stay in "40-wheel" units. At cruise (t > 6 s, W 34; `wheel_req.py`):

   | | wheel target | wheel speed | median request / limit | request ≥ 0.95 × limit |
   |---|---|---|---|---|
   | model_5500 | 41.7 rad/s | 32.6 rad/s | 1.16 | 99 % of ticks |
   | g1 / m26 | 39.7 rad/s | 32.0 rad/s | 0.95 | 48-49 % |

## 4. A wheel cap added afterwards costs model_5500 its speed (`wcap.py`, W 34, 3 seeds)

| arm | wheel duty | any wheel > 35 rad/s | thigh / knee | rule | peak | 100 m | time to 6 m/s |
|---|---|---|---|---|---|---|---|
| model_5500 | 95.6-96.3 % | 15.1-15.5 % | 23-24 / 36.8-37.1 % | FAIL | 6.55 | 17.27 s | 4.18-4.44 s |
| xc94 (drive ≤ 0.94 × limit) | 35.8-37.0 % | 7.6-9.1 % | 22 / 35.5-36.1 % | FAIL (wheel, knee) | 6.42 | 17.69 s | 5.08-5.16 s |
| xc90 (≤ 0.90 ×) | 9.6-9.9 % | 4.3-4.7 % | 21 / 34.8-35.4 % | FAIL on 2 of 3 seeds (knee) | 6.38 | 17.91 s | 5.46-5.66 s |

(dash window, corrected `rt_rules.py`)
| xc94w35 (+ wheel target ≤ 35) | 0 | 0 | 0 | — | 2.72 | 38.6 s (stride never starts) | — |

- Most of model_5500's speed edge comes from driving the wheels past the limit all the time.
- A cap added afterwards removes it (xc94 is 0.18 s slower than m26 over 100 m).
- A wheel target ceiling kills the stride trigger: m22-family gaits need wheel targets above 35.
- With the dash window the knee is at the line in every arm (34.8-38.2 %). Meeting the rule needs leg work, not only a
  wheel cap.

## 4b. Codex 245 — accepted changes to the plan

1. **Score the dash window only.** Done: `rt_rules.py` now scores from the command step to 100 m.
2. **Teacher ramp edges.** Screen 0.80-0.90 and 0.75-0.90 next to 0.80-0.95.
   - At W 26, 0.80-0.95 shows m22 its 33-35 rad/s stride cue only at 91-93 % of W.
   - A loaded wheel may never get there.
   - Check first lift and sustained stride.
3. **T2 (effort mapping) only if there is headroom.**
   - The simpler baseline is T1 plus a signed limit at the real speed (T3).
   - T2 must clip ρ and handle reverse and braking.
   - Test it from rest, in stride and after a speed drop: a falling wheel can pull the mapped target down, as gsat v1
     did.
4. **Staged training, not everything at once.**
   1. Warm-start model_5500, after its full battery.
   2. First reset-only W 30-40.
   3. Extend the low tail to 28, then 26, once the capped stride passes there.
   4. Add mid-episode W switches as a separate step, with a slew and alignment checks on the W record.
5. **Compliance.**
   - Test a physics-rate wheel governor: below 95 % in cruise, short launch bursts against a per-wheel budget.
   - Then a short governor-in-the-loop continuation at fixed W 34, with a per-joint duty cost including the knee,
     before widening W.
   - Keep uncapped model_5500 as the speed reference.

The port (`patch_m28.py`) already has every switch separate (`XT_W8`, `XT_W8_RAMP`, `XT_W8_CHG`, `XT_W8_TEACH`,
`XT_W8_TURN`), so these stages are env-file changes. Smoke test on Mars passed:
- W recorded per transition: mean 34.4, min 29.5 while ramping;
- about 0.4 W changes per policy step on 256 envs, as expected;
- the W-aware labels are live on the teacher rows.

`m28_teach_parity.py` shows that the training-side teacher equals the evaluator teacher (≤ 2e-6).

## 5. The m28 plan

**Idea:** start from model_5500, so the stride down to W 26 and the launch are already there. Fix the teacher so it no
longer teaches the two flaws, and copy again with the friend's W recipe.

**Step A — teacher screen (laptop, before any training, ~1 h).** Constant-W wrappers on m22 (W is known per run in the
evaluator, as it will be in the training label pipeline):

- **T0** = view ×40/W (the friend's teacher, as a reference).
- **T1** = *ramped* view. The scale goes from 1 at low wheel speed to 40/W near the wheel's limit:
  `f(w) = 1 + (40/W − 1) · ramp(w / W; 0.80, 0.95)`. Below 80 % of W the teacher sees the true speed (correct
  tracking); near the limit it sees "flat out" and strides (the stride trigger is kept).
- **T2** = T1 + wheel effort mapped back to the real wheel.
  - m22's request as a fraction of the 40-wheel limit at the speed it sees, ρ = 0.5 (t − w_seen) / L(w_seen).
  - This is re-issued as the same fraction of the real wheel's limit: t_real = w + 2 ρ L(w).
  - So "flat out" in m22's frame becomes "flat out" for the real wheel, not 116 % of it.
- **T3** = T1 + drive ≤ 0.94 × limit (the plain cap, for comparison).

**Gates for the teacher to go into training:**
- dash at W 35 / 34 / 33 / 30 / 28 / 26: peak and 100 m no worse than model_5500 at the same W beyond seed noise
  (or, if every compliant teacher costs speed, the smallest loss, shown to the team lead before choosing);
- steady cmd 2 / 3 / 4 / 5 at W 33 / 28: within ±5 % of the command;
- motor rules PASS at W 34 (every joint ≥ 95 % for < 35 % of the dash), wheel > 35 rad/s ≤ model_5500's 14 %;
- launch dip ≤ 3-4°, no self-contacts.

**Step B — training run m28 (Mars).**
- Start, parent and anchor: **model_5500**.
- Teacher: the Step A winner (W given to it per transition, recorded like our b4 / m27 masks).
- W recipe: the friend's (half 34-36, half spread, 30 % changed every 2-6 s), with the spread widened from 30-40 to
  **26-40**. model_5500 already strides at 26 (5.94 m/s); the teacher must pass at 26 in Step A.
- Rows: the teacher labels flat, unloaded, straight rows as in m25 / m26; the parent holds everything else; f112 or
  m26 for turns. To be checked against the friend's recipe: which rows ww1 gave the teacher.
- Launch: no extra launch lane. m27 showed it doesn't move the launch; model_5500's launch is already the best we have.
- 300-400 updates, λ 1000, LR 2e-5, as m25 / m26.

Code: the friend's `phase4_wheelw_env_cfg.py` (W at reset and mid-episode) and `wheel_bc.py` (`WheelTrackBCPPO`, W in
the label pipeline) should be reused if we can get them. Otherwise we port the same two pieces into our stack: per-env
damping is already in `patch_m24.py`; the mid-episode change and a per-transition W record for the teacher are new.

**Step C — evaluation (Mars).**
- Full 12-seed battery at W 35 / 34 / 33 on every saved checkpoint, plus the dash at W 30 / 28 / 26.
- Steady commands at W 28.
- Motor rules from physics-step logs over the whole dash.
- Launch timing.

**Gates for m28 vs model_5500 and m26 @6000:**
- stride kept down to W 26;
- tracking within ±5 % at cmd 2-5;
- motor rules PASS;
- 100 m at W 33-35 no worse than m26 @6000; we aim for model_5500's level, and any loss is shown, not budgeted;
- no new self-contacts;
- wheel gap ≥ the parent's;
- launch dip ≤ 3-4°.

## 6. Open points

1. The friend's code: where is it (repo / branch / machine)? Reusing it avoids a second implementation of the same
   randomisation.
2. Which rows ww1's teacher labelled (flat only, or all straight rows), and its slope / turn handling. These decide
   whether model_5500 also kept m26's slope gains (not yet measured: it has had dash and steady-command tests only).
3. model_5500 has not had the full battery (turns, pushes, blocks, slopes, payload, delays). It runs on Mars after the
   m27 battery finishes; it is needed before it can be the start point.
4. m27 (launch lane from m26 @6000): its launch did not move in training. Its battery is running and will show whether
   its low-W spread helped; it is otherwise superseded by this plan.
