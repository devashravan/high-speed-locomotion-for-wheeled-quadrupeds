p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj4_sim2real_plan.md"
s = open(p, encoding="utf-8").read()
s += """
## Autopilot: m22 result, mechanism, promotion (3 Dec ~19:00)
- m22 vs m20b (same seeds): nominal dash 0/12 failures (m20b 1), smallest wheel gap 189 vs 172 mm; 36 paired dashes
  equal at 0 ms, 0.026 s faster at 20 ms; calves / braking a bit smoother; slopes +0.01-0.02; battery 257 vs 258/306;
  uneven 8 cm at fixed 20 ms on 36 fresh seeds 32 vs 30/36. Drifting delay: tau 100 ms dash / push / brake 6 / 7 / 4
  (m20b 10 / 9 / 1), tau 500 ms 6 / 3 / 2 (3 / 3 / 0): not fixed overall (28 vs 26 failures).
- Mechanism (`collab/obj4/diag_drift.py` on full traces): every failure is a same-side front-rear wheel touch. The
  same-side wheel distance swings ~300-990 mm each stride; the touch comes ~80-160 ms after the delay jumps UP to ~20 ms
  mid-sprint. A constant 20 ms is fine, so the problem is the adaptation transient of a blind policy that infers the
  delay from 0.12 s of history.
- Decision (Codex 232 criteria): **m22 @5342 is the objective-4 checkpoint**, drifting delay recorded as partly open.
- Follow-up m22b: from m22, drifting delay on 60 % of envs with hold 50-300 ms (the failing regime), copy x0.05 there.
"""
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
