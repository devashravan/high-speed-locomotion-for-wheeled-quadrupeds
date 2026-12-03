# 213 — Brief for an INDEPENDENT plan: should we optimise our teacher rules instead of hand-tuning them?

Write your answer to `213_codex_plan.md` in this folder. Analysis and planning only: no code edits, no launches.
Claude is writing its own plan in parallel (`213_claude_plan.md`); you will not see it until you have written yours,
then each attacks the other's (round 214) and we write one conclusion for the team lead (round 215). Do not hedge
toward what you think Claude will say. If the honest answer is "this will not help the model", say so and say why.

## The team lead's request (his words, lightly trimmed)

"our method of making the teachers and wrappers for boosting speeds is almost like hit and trial. we have never really
tried to find the optimum way or optimum value that we will tweak or constrain. so what if we try to find that optima,
wont that be better for both the model and our presentation. u gave me many papers that i may cite but i realised we
are not even using their method, we are just using the ideology of producing the wrapper, not the way of producing
that wrapper. so i want us to optimise that."

Papers he found: (1) SafeOpt, Berkenkamp et al., arXiv 1509.01066 (safe Bayesian optimisation of controller
parameters, quadrotor); (2) Kohl & Stone 2004, policy-gradient RL for fast quadrupedal locomotion (finite-difference
gradient on gait parameters, Aibo); (3) Morris 1991, factorial sampling plans (elementary-effects screening);
(4) Anthony et al. 2017, arXiv 1705.08439, Thinking Fast and Slow / Expert Iteration (tree-search expert + apprentice).

## What we actually do today (facts)

- Policy: one blind MLP (360 obs -> 16 actions, 50 Hz) for the DHAV-Hy wheeled quadruped, plus its own frozen
  velocity estimator. Submission m17a @4415: 100 m in 16.57 s, peak 6.896 m/s (36 seeds).
- "Teacher" = the parent policy wrapped by a stateless TorchScript rule with a handful of scalar parameters. Rule
  families so far (`D:\inter iit\final-submission\train\teachers\pwrap.py`, `wshow3.py`, `qcalm.py`, `bramp.py`;
  new screens `collab/push_m17/yband.py`, `collab/slopes_m17/vbias.py`):
  - output-space: joint-target offsets, stroke gains about a centre, timing lead / lag, caps, gated by command /
    wheel speed / own speed estimate / shake;
  - input-space: the policy is shown a different command, different wheel speeds, or a biased own-speed estimate
    (e.g. `wshow3 a=4`: legs see wheels 4 rad/s faster; `vbias b=4`: v_hat + 4 m/s uphill switches the striding gait
    on, 15 deg 2.3 -> 4.4 m/s with no training).
- Tuning so far: one lever at a time around one base point, 2-5 hand-picked sizes each, then hand-combined; accept
  the largest size that passes the gates. All screens are in `collab/brawl193/digests/levers_tables.md` (375 records,
  101 batches: delta held speed / 100 m time / wheel gap / pitch / self-contacts per lever and size, 0 and 30 ms).
  Combination effects were mostly found by hand (e.g. stride gain closes the wheel gap, calf offsets reopen it).
- Then a copy stage: TrackBCPPO (PPO + copy term λ 1000 toward the teacher's actions on the student's own rollouts,
  DAgger-style), 310 updates x 4096 envs, ~40 min on one GPU. The student does not fully reproduce the teacher
  (examples in `final-submission/CHANGES.md` stages 48-57: teacher 6.449 -> student 6.374; m16 pilot "weak copy barely
  moved").
- Evaluation (MuJoCo, separate from training sim): one 100 m dash ≈ 20 s wall on a laptop core; the training
  machine runs ~20 evaluator processes at once (36-seed dash at 0/10/20 ms delay ≈ 5-6 min). Sensor noise seeds make
  results stochastic (per-seed peak sd ≈ 0.02 m/s; pass/fail counts on obstacles are much noisier: 6 seeds x 18 cases).
- Objective: peak speed and 100 m time on flat (xTerra's leaderboard = trunk peak vx), and xTerra's own sweep: flat +
  15 / 25 deg slopes, commands 1..7, reverse, lateral, yaw, pushes, 10 kg payload.
- Constraints (the team lead's hard rules; every candidate must keep them): no fall, no self-contact, same-side wheel
  gap not below the parent's (0 / 10 / 20 ms), leg torque <= 95 % of the DC limit with duty limits, wheel speed target
  <= 40.5-41 rad/s, launch nose dip <= 3-4 deg, no leg tuck, obstacle group >= parent, payload 21/21, body clearance,
  deploy gains never changed. Identity (rule off) is always feasible by construction.
- Known failure modes of hand-tuning: one-seed artefacts (a 40 deg dive that was one trajectory), gains on flat that
  break obstacles or 30 ms delay, wrapper gains that the student does not keep, rules that fight each other's gates.

## What I want from you

1. **Verdict first:** would a formal optimisation of the rule parameters actually benefit (a) the model within a few
   days of work and (b) the presentation / report? Separate the two. What is the realistic upside in m/s or seconds,
   given the data in `levers_tables.md` (is the response surface flat near our hand-picked values, or are there
   interactions we never searched)?
2. **Your method, concretely:** search space (which parameters, how many, bounds), objective and constraint handling,
   noise handling (seeds, common random numbers), budget in evaluator runs and wall-clock, parallelism (batch of ~20),
   stopping rule, and how the optimum is validated before a copy stage. Name the algorithm you would actually run
   (constrained BO, SafeOpt / SafeOpt-MC, CMA-ES, finite-difference policy gradient à la Kohl & Stone, successive
   halving, ...) and why the others are worse here.
3. **Each of the four papers:** what part of its METHOD (not ideology) would we genuinely be using, and what would be
   an overclaim. In particular: is SafeOpt's safe-exploration machinery needed at all in simulation where an unsafe
   evaluation costs nothing? Is Expert Iteration an honest description of "optimised wrapper -> copy stage -> repeat"?
4. **The teacher -> student gap:** the optimum of the wrapper is not the optimum of the distilled student. How should
   the method account for it (robust optimum, learnability penalty, optimise in a space the student can represent,
   closing the loop over generations)?
5. **Rule discovery vs parameter tuning:** most of our gains came from finding a new rule (structure), not its size.
   Does an optimiser help with structure at all, and is there a uniform parameterisation (e.g. bounded input-space
   shifts per speed band) that would make structure searchable?
6. **The cheapest decisive experiment:** one pilot that would tell us in < 1 day whether to adopt this (what, on which
   parent, against which hand-tuned result, pass / fail rule).
7. **More literature** that fits better than the four above (title, authors, year, one line on the method we would
   use). Only papers you are confident exist; mark any you are unsure of.

Length: as long as it needs, but lead each section with the conclusion.
