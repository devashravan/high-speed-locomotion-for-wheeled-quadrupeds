# 231 — Objective 3 decision (autopilot; the team lead is asleep and asked me to consult you for choices)

Write `231_codex_reply.md` (half a page). No code, no launches.

Team lead's rules: **speed must drop as little as possible** (no allowance; he will push the dash past 6.9 m/s later);
no hardware exists, everything is judged in simulation.

Result (`collab/obj3/confirm3b_report.txt`, 12 fresh seeds, paired vs parent m18v): standing-posture rule = rear wheels
moved forward (leg-IK offsets at constant height), active only at zero command AND wheels nearly stopped (gate on the
policy's own wheel speeds); sprint / turn / sideways untouched (identity, verified).

| | rear +40 mm | rear +60 mm |
|---|---|---|
| standing energy proxy (pos. work + 300 x copper) | -35 % | -40 % |
| standing, 10 kg front / rear payload | -15 / -35 % | -19 / -37 % |
| standing 15 deg facing up / down | -7 / -30 % (slide -0.7 m) | -8 / -41 % (slide -1.6 m) |
| go-stop (0 -> 2 -> 0 m/s) | -6 % | -7 % |
| braking 7 -> 0 nose dip | +0.4 deg (n.s.) | +0.4 deg (n.s.) |
| 100 m dash 0 ms (the evaluator stands 1 s first, so the launch starts from the shifted pose) | **+0.017 +- 0.024 s (t 2.5)**, peak -0.006 (n.s.) | **+0.025 +- 0.029 s (t 2.9)** |
| 100 m dash 20 ms | +0.006 s (n.s.) | +0.021 s (t 3.0) |
| falls / contacts | none | none |

Options: (A) adopt +40 mm; (B) adopt +60 mm; (C) reject (keep the parent's stance); (D) something to remove the launch
cost (e.g. ramp the offset out over the last standing frames? the rule is stateless and sees only the command, the
6-frame history and wheel speeds). Pick one with a reason in a few lines, considering the speed rule and that the
student is distilled from the teacher afterwards (a trained student may launch from the shifted pose differently).
