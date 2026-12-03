# 234 — Drift fix: converge on one plan

Write `234_codex_reply.md` (at most 1.5 pages). Read `233_claude_plan.md` and your `233_codex_plan.md`. No code, no
launches. We agree on the core (post-jump clearance fine-tune first, probes before any architecture change). Settle:

1. **Replay study first?** I accept it if it is cheap: an evaluator option for a SCRIPTED delay schedule (e.g. 3 ms
   until t0, then 20 ms held 200 ms, then 3 ms), t0 swept over one stride at 7 m/s in 20 ms steps, against a sham (no
   jump) on identical noise / terrain seeds, m22 and m20b. Output: same-side gap minimum after t0 per phase. Is that the
   replay you mean, and what result would make us NOT run the fine-tune?
2. **Drift exposure and anchoring.** m22b (60 % drift on all rows, copy x0.05) broke clean cells. My proposal: drift
   only on sprint rows (~20 % of envs) and full anchoring elsewhere; yours: keep m22's 35 % mix. Pick one and say why.
3. **Hinge.** Threshold 190 vs 220 mm (wheels touch at 172; m22 nominal minimum 189 mm, typical stride minimum
   ~280-340 mm); window 200 ms after a rise >= 10 ms ending >= 15 ms; gate latched at > 5 m/s at onset. One choice.
   Also: physics-rate distance needs the wheel bodies' world positions in the env (cheap in mjlab), fine?
4. **Probes for the architecture question.** My "can 6 frames predict the current lag at all" regressor vs your
   "lead time at matched false alarms for 6 / 8 / 12 frames". Merge into one probe.
5. **Paper list for this sub-objective** (4 of ours: Li 2025, Sandha 2020, Wikman 2026, Gravina 2026): agree.
Then the merged plan as numbered steps with gates (keep your gate list; add the nominal-gap floor 189 mm and the
battery check).
