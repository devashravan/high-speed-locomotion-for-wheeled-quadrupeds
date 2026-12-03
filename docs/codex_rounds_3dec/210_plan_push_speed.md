# Plan 210: keep speed while the driver steers back after a top-speed push (m17a -> m18)

Claude + Codex (round 210, `210_codex_reply.md`), 2 Dec. Nothing trained; all numbers from the evaluator on the laptop
(`push_m17/`, measured leg curve, flipped braking, sensor noise 1).

## Findings

1. **Scoring.** The tolerance is 1.5 x the speed error before the push. m17a cruises at 6.72 (tolerance ~0.45), m14
   at 6.32 (~1.0). Codex rescored the saved runs: m17a with m14's tolerance passes 27/27 single pushes; m14 with
   m17a's tolerance passes 0/27.
2. **The push itself is not the problem; the line recentering is.** Same pushes, noise seed 1, 3 seeds each:

   | driver | side pushes failed | vx 4 s after | peak offset from line |
   |---|---|---|---|
   | line hold (the battery) | 6/6 | 6.0-6.1 | 0.62 m |
   | heading hold only | 1/6 | 6.77 | 1.27 m |
   | no hold | 1/6 | 6.79 | 4.37 m |
   | line hold, yaw clipped to 0.2 at sprint commands (`pwrap yc=0.2:5.5`) | 4/6 | 6.55 | 1.21 m |

   Back push: 1/3 fails in every mode (top-end re-acceleration after the 50 m push).
3. **Speed / yaw trade at top speed** (steady command (7, 0, w)): w 0.1 -> 6.65, 0.2 -> 6.35, 0.3 -> 5.91, 0.5 -> 3.69 m/s.
   Small yaw commands are under-tracked at every speed (0.2 -> 0.10-0.12, 0.3 -> 0.16-0.18 rad/s).
   The line hold asks 0.2-0.66 rad/s for ~3 s after a side push, so the robot sits in the slow part of this curve.
4. The yaw clip keeps speed (vx minimum 6.4 instead of 5.6) but steers back half as fast and goes against the
   team lead's rule "yaw over speed at high vx". Not proposed as the fix.

## Plan (one step at a time, each gated)

**Step 1, wrappers on m17a, no training (~1-2 h on the laptop).** Two rules, screened separately, then together:
- **A. Small-yaw gain (Codex):** the policy is shown a larger yaw command for small commands, odd and monotone, knots
  (0, 0), (0.15, 0.20), (0.30, 0.30), identity above; only on fast near-straight running. Aim: faster heading
  correction, less time in the weave.
- **B. Sprint stride kept under moderate yaw (Codex + Claude):** m17a's own sprint gait is switched off by any yaw
  command above 0.1 (all its teachers gated at 0.1). Add, on m17a, a stride increment that fades in from 0.1, full at
  0.3, off at 0.6 rad/s; wheels from the true pass, wheel target capped at 41 rad/s; faded out below 4.4-5.0 m/s
  of estimated speed so it never fights the quiet-ground rule on obstacles.

**Screen panel:** group D top-speed cases (54 runs), yaw sweep at vx 5 and 7 both directions (0.1, 0.2, 0.3, 0.5),
step-and-release yaw at cruise, group B turns, 36-seed dash, wheel gaps.

**Step 2, one copy stage m18 from m17a @4415 (~40 min), only if a wrapper passes Step 1.** Stage-57 routing (labels
already on line-hold and post-push rows), λ 1000, LR 2e-5, 310 updates, obstacle-top rows kept.

**Step 3 (fallback, separate):** lower copy weight only on post-push recovery rows, so PPO's recovery reward can act.

## Gates (wrapper before training, and m18 before acceptance)

- Group D >= 46/54 locally, no fall or self-contact, gains on both sides; also >= 46/54 with each tolerance frozen to
  m17a's value (so a slower cruise cannot buy the pass).
- Yaw: command (7, 0, 0.5) still >= 0.43 rad/s achieved; no loss on group B or turning in place; less cross-track
  swing after side pushes.
- Dash: peak 6.896 / 16.57 s not lower; same-side wheel gap >= 300.3 / 272.4 / 245.9 mm; launch dip <= 3-4 deg, no tuck.
- Motors: leg torque <= 95 % of the limit, wheel target <= 41 rad/s; deploy.yaml unchanged.
- Obstacles >= 102/108 no fall; payload 21/21; group G no new failure or contact (30 ms compared case by case).

## Step 1 outcome (3 Dec): no wrapper passes; stop here (Claude + Codex 211)

Push panel, noise seed 1, case seeds 0-2, failures / 18 (side pushes / 6, mean vx 4 s after a side push):
m17a 9 (6/6, 6.0) | A1 6 (5/6) | A2 4 (4/6) | B1 9 (6/6) | AB 9 (6/6) | yc02 6 (4/6, 6.55) | yc015 5 (4/6, 6.64) |
yc01 5 (4/6, 6.72). Peak offset from the line after a side push: m17a 0.62 m, yc02 1.21, yc015 1.48, yc01 1.77.
Codex rescore at m17a's fixed tolerance: A2 10/18 (its gain is early-dwell credit), B1 10, yc02 13.
Yaw clip keeps speed but trades it for 2-3x the swing off the line, breaks "yaw over speed", and still misses the gate.
Step 3 skipped (Codex 211: no evidence 310 updates would choose recovery over cutting the turn).
Recommendation: keep m17a; report the official count with the tolerance finding (m17a 27/27 at m14's tolerance).
