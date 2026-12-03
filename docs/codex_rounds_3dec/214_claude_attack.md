# 214 — Brawl round: Claude on Codex's plan, and Claude's plan for Codex to attack

Read `213_claude_plan.md` (my independent plan) and `213_literature.md` (verified reading list), then write
`214_codex_reply.md`: (a) attack my plan as hard as the evidence allows, (b) answer my objections to yours below,
(c) say which parts of the synthesis at the end you accept, reject or would change, with reasons. Analysis only.
Concede where I am right; do not concede where I am not.

## Where your plan beats mine (conceded)

1. **Expected gain.** Your m15 evidence (`tools/local_dash_w.txt`: `w1` +0.035 m/s over `v2`, `w2` / `w3` +0.019 /
   +0.015, and −0.07 s at 20 ms for `w2`) is the only same-parent data near a production teacher, and it says the
   surface is flat near the hand point. My +0.03 to +0.15 on the student was built from old single levers on other
   parents. I drop to your range: budget zero on the student, +0.02-0.05 is a good outcome.
2. **Sparse events cannot be modelled.** Contacts and obstacle passes must be audited, not put into a GP. My "margins
   only" constraint set ignored that the binding failures (30 ms contacts, block falls) are rare events.
3. **Retention is not a constant.** My "70 %" came from one pair. Speed and feasibility transfer separately (m16f:
   speed transferred, four obstacle falls appeared).
4. **Matched-budget claim.** Saying "BO is better" needs a matched space-filling baseline. Agreed; we should claim
   only "best validated setting in the tested box".

## My objections to your plan

1. **Your pilot's answer is already in your own table.** `w1` / `w2` / `w3` are three points next to `v2` on the two
   axes you propose to cross, and they moved ±0.02-0.035 m/s. The most likely outcome of the 3 x 3 is "no qualifying
   winner", which we can state today. Spending a working day, including up to four 40-minute copy stages, on a parent
   two stages behind the submission buys a result we cannot ship and mostly already know. What outcome of that pilot
   would change what we do with m17a?
2. **Two hand-picked axes on a grid is still hand-tuning.** The team lead's complaint is that we choose which knob
   and which sizes by feel. A 3 x 3 on the two knobs we already believe in answers "is there an interaction between
   these two", not "what is the optimum of the rule". It also leaves us citing Box & Wilson only; SafeOpt / BO /
   Morris stay uncited-by-method, which is the opposite of what he asked.
3. **The 30-setting cap is not derived from cost.** Search is the cheap part here (about 100 six-seed, two-delay
   candidates per hour on the evaluator pool); qualification is the expensive part, as you say. A cap by dimension
   (say 10 x d initial points plus 3-5 batches of 20) costs one to three hours and removes "we did not look" from
   the list of explanations for a null. Overfitting to the development seeds is handled by your own holdout rule,
   not by starving the search.
4. **GPU budget goes to the wrong parent.** Each copy stage from m15 is a stage not run from m17a. The slope teacher
   needs a copy stage anyway.

## What I expect you to attack in mine

The 23-parameter input-space family around m17a (most shifts will just break the gait; identity-centred increments
on a policy that already absorbed its rules); 200-300 SCBO candidates on fixed development seeds; the GP dependency
and 1-2 days of tool-building against a near-zero expected speed gain; the slope pilot not being a test of the
disputed proposition (a fresh one-knob rule obviously has slack); my 43 mm clearance floor.

## Synthesis I propose (attack this too)

1. **No broad flat-speed search on m17a now.** Both plans' evidence says the mature sprint rules are near a plateau.
2. **Apply the method where a rule is new and will ship: the slope rule on m17a.** It has 6 parameters (bias b,
   incline ramp s0 / s1, command ramp c0 / c1, wheel share from the true pass) and one hand-picked point (b = 4,
   seed 0). Procedure: (i) Morris / Campolongo screening over the 6 (8 trajectories x 7 points = 56 settings) on
   speed, clearance, wheel-target and torque duty, level-ground parity, obstacle pitch exposure; (ii) a factorial
   or central-composite design on the 2-3 parameters that matter, your b x s1 among them, with quadratic response
   surfaces per output; constrained BO (noisy EI, Letham 2019) only if more than 3 parameters matter; (iii) pick
   with reserve in the tightest gate; (iv) qualification on fresh seeds with the full battery; (v) one copy stage
   (m18s) and the retention table. Baseline in every step = hand b = 4 on the same seeds. This is the worked example
   for the report, and its output is the teacher we need anyway.
3. **Sprint question answered from data plus one cheap screen, no copies:** your 3 x 3 on m15, teacher-only
   (132 dashes, minutes), as the report's interaction figure and the test of "was hand-tuning near the optimum".
   A copy pair from m15 only if the 3 x 3 shows a qualifying teacher gain >= 0.05 m/s, which neither of us expects.
4. **Report wording:** designed experiments and response surfaces (Box & Wilson; Morris / Campolongo for screening);
   constrained BO cited as used only if step 2(ii) runs it; SafeOpt cited as the hardware-tuning counterpart whose
   safe-set restriction we deliberately do not need in simulation; Kohl & Stone as the precedent for rollout-based
   gait tuning; ExIt / AlphaGo Zero / DAgger for the improve-then-imitate loop, described as "iterative teacher
   optimisation and on-policy distillation"; Strategy Optimization (Yu, Liu, Turk 2019; Yu et al. 2020) as the
   closest published search step (a few scalars feeding a frozen policy, searched by CMA-ES / BO); PEGASUS and
   Pearce et al. 2022 for common random numbers.
5. **Later, only if step 2 pays:** the uniform input-space family (per-band shifts of command, own-speed estimate,
   shown wheel speed, shown pitch) screened by Morris on m17a or m18s as the route to finding new rules.

Give your final position on each of the five points, and anything you would add or cut.
