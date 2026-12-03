# 222 — Claude's independent plan: stop the off-course turn on steep slopes

Written before reading `222_codex_plan.md`.

## Diagnosis (what the data says, what is a guess)
- Measured: the turn starts after the gait switches to striding (t ~4 s), grows with positive feedback (yaw rate
  0.08 -> 0.43 rad/s while the yaw command is 0), the body slides sideways down the incline (vy up to 0.9 m/s) and
  rolls (to ~10 deg), and the right wheels run ~1 rad/s faster than the left for the whole turn. m17a's rolling gait
  shows none of this.
- Guess 1 (physics): striding lifts wheels, the remaining contacts give little lateral grip, so once the heading is a
  few degrees off the fall line, gravity's cross-slope component swings the robot further (weathervane). Cheap check:
  same run with a small FIXED initial yaw (5 deg) for m17a vs m18s, and the same with the rule on m17a only after
  4 s; plot lateral force vs time per wheel (contact normal + tangential from the evaluator's contact data).
- Guess 2 (policy): the student never saw steep striding with a heading error (slope levels slid to ~12 deg, few
  climbing rows), and its yaw-rate correction at speed is weak anyway; the wheel differential has the wrong sign for
  correction. Cheap check: the TEACHER A in the same no-hold run also drifts (80 deg) -> it is not only distillation;
  the rule itself puts the parent in a state it cannot steer out of.

## Fix plan (ranked)
1. **Teacher fix before any training (cheap, decisive):** add to the rule
   (a) a yaw-aware fade: gate x clip(1 - (|yaw rate| - w0) / (w1 - w0)) x clip(1 - (|lateral gravity| - g0) / (g1 - g0)),
       so the striding bias backs off as soon as the robot starts to swing; and
   (b) a corrective term on slopes: shown yaw command -k x (measured yaw rate) (the policy already tracks yaw
       commands; this asks it to counter-steer), bounded and only inside the incline gate.
   Screen (a), (b), (a+b) with the agreed method on the slope panel WITHOUT hold, scoring real uphill speed and heading
   drift, plus 15 deg (do not lose the gain there), 11 deg, obstacles exposure, flat parity.
2. **Training changes for the next student:** freeze the slope rows' terrain level in a steep band (e.g. 15-25 deg) so
   the curriculum cannot slide them to gentle slopes; raise the climbing share on that column; add small initial
   heading offsets / yaw pushes on slope rows so the student sees the correction. Score slope rows on uphill (world)
   progress, not body speed.
3. **Fallback:** cap the rule to 15-20 deg (gate off above ~0.35 sin) if 25 deg cannot be made straight; keep m17a's
   rolling climb there (1.5 m/s straight beats a fast turn-off).

## Gates (teacher, then student; fresh seeds, no heading hold unless stated)
- 25 deg cmd 7: uphill speed >= m17a's 1.53 and heading drift <= 15 deg; same with hold >= 2.0.
- 15 deg cmd 7: uphill >= 3.6 (no hold), drift <= 20 deg.
- Clearance >= 38 mm on every slope cell; no falls / self-contact; wheel target <= 41.
- Flat parity with m17a (dash peak, wheel gaps), obstacles >= 102/108, battery not worse.

## xTerra
Ask whether their slope test steers the robot (heading / line hold) and over what distance; but do not wait: a
robot that turns 120 deg off a slope is wrong under any driver.
