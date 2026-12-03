# 232 — Objective 4: the drifting-delay fix did not work; what next? (autopilot; team lead asleep)

Write `232_codex_reply.md` (under one page). No code edits or launches; you may read anything under `D:\inter iit`.
Rules: no speed may be traded; bars / step / mixed do not count; minimal randomisation; no hardware; no kp / kd changes.

## Facts
- Sweep on m20b (`collab/obj4/sweep4_m20b_report.txt`) and on m22 (`collab/obj4/m22_eval.log`, same seeds 0-11,
  12 per cell). Failures are all same-side front-rear WHEEL TOUCHES (gap 155-165 mm; wheels touch at 172), no falls.

| mode | m20b dash / push / brake | m22 dash / push / brake |
|---|---|---|
| nominal | 1 / 0 / 0 (gap 172) | 0 / 0 / 0 (gap 189) |
| delay redrawn every policy step, uniform 0-20 ms | 0 / 1 / 0 | 0 / 0 / 0 |
| drifting: redraw with p = 1 - exp(-20 ms / 100 ms) per step, held otherwise | **10 / 9 / 1** | **6 / 7 / 4** |
| drifting, tau 500 ms | 3 / 3 / 0 | 6 / 3 / 2 |
| fixed 20 ms | 0 / 0 / 0 | 0 / 0 / 0 |

- m22 = 310 copy-stage updates from m20b (LR 2e-5, lambda 1000), 35 % of envs with drifting delay (0-20 ms,
  tau log-uniform 20-500 ms per env), copy weight x0.1 on those rows; terminations on self-contact are on;
  wheel-gap penalty XT_M2_W_GAP 2.0 exists. Elsewhere m22 is good: 36 paired dash seeds equal at 0 ms, 0.026 s faster at
  20 ms; calves / braking slightly smoother; slopes +0.01-0.02; panel clean; battery running.
- Training delay = mjlab DelayBuffer (returns the target `lag` physics steps back, lags 0-4); the evaluator queues
  targets (never rewinds). For lags <= one policy step (4 physics steps) the two agree, I checked the indexing.
- Fixed 20 ms is fine, per-step jitter is fine: the failure needs the delay to CHANGE and then stay for ~100 ms.
  Hypothesis: when the delay drops (20 -> 0 ms) the next targets arrive early / one target is skipped; when it rises
  (0 -> 20 ms) the last target is held 20 ms longer; at 7 m/s strides the front and rear wheels on one side then
  close up.

## Options
(A) a longer / stronger m22b (e.g. 600-900 updates, drifting delay concentrated on sprint and push rows, BCW 0, or a
    higher wheel-gap penalty on those rows);
(B) promote m22 as the objective-4 checkpoint (better nominal clearance, faster at 20 ms) and report drifting delay as
    open;
(C) keep m20b;
(D) something else (e.g. a teacher rule: when the policy's own measured joint tracking error suggests extra delay,
    shorten the stride / widen the same-side wheel gap; or train with a minimum same-side wheel gap constraint).
Pick, with reasons and the cheapest test that would show it works before a long run.
