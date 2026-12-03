# 213 — Claude's independent plan: optimise the teacher rules instead of hand-tuning them

Written before reading `213_codex_plan.md`.

## 1. Verdict

- **Presentation: yes, clearly.** Today the honest description of our method is "one lever at a time around one base,
  2-5 hand-picked sizes, largest that passes". A defined pipeline (screen -> constrained optimisation -> validation ->
  distillation) with a "hand-tuned vs optimised" comparison is defensible and lets us cite methods we really run.
- **Model: probably a small gain on flat speed, a larger gain in reliability and on the newer rules.**
  - Against a big speed gain: single levers saturate early (rear lead: +0.136 held at 0.2, flat at 0.4, falling at
    0.6; fold +0.06-0.12; most others < 0.05). The student keeps only part of a teacher's gain (m3 6.199 -> teacher
    6.449 -> student m5 6.374: 70 %). The trot ceiling I computed is 7.2-7.7 and m17a is at 6.9.
  - For some gain: combinations were never searched (`levers_tables.md` section 4 lists six untried pairs); the
    trade-off slopes there (speed vs wheel gap vs pitch) say the constrained optimum is a multi-lever point, which a
    one-at-a-time search samples badly; input-space rules found by accident had the largest effects (wshow legs,
    vbias uphill 2.3 -> 4.4 m/s).
  - My estimate: +0.05 to +0.2 m/s peak at the teacher inside the existing rule families, so +0.03 to +0.15 after
    distillation. A guess, to be replaced by the pilot.
  - Where it should help most: rules we have just hand-picked with almost no search (slope bias b = 4, its gates;
    yaw band), and picking a point with margin instead of "largest that passes" (our repeated failure: gains that
    break obstacles, 30 ms or the copy).

## 2. Method

**Problem.** Teacher = parent policy wrapped by a rule with parameters θ in a box; θ = 0 is the parent (always
feasible). Maximise J(θ) subject to g_i(θ) <= 0, all measured by the evaluator.
- J: mean over seeds of the leaderboard quantity for the rule's purpose (flat: trunk peak and 100 m time; slopes:
  mean peak over the slope x command grid).
- g_i as continuous margins, not counts: smallest same-side wheel gap minus the parent's (0 / 10 / 20 ms), smallest
  body clearance minus floor, launch dip minus 3.5 deg, motor duty minus limit, wheel target minus 41; a fall or
  self-contact = margin below zero.

**Noise facts that shape it** (`levers_tables.md` section 5): the evaluator is bit-reproducible per seed; the mean
peak over 12 seeds has a standard error of 0.004 m/s, so J is almost noise-free with 6 seeds. Worst-seed gap and
contact counts are not (5-34 mm swings between seed sets). So: optimise on a FIXED seed set (common random numbers),
carry safety buffers on the constraints (gap >= parent + 5 mm, clearance >= floor + 5 mm), and validate on fresh seeds.

**Step A, screening (Morris, done properly).** r = 8-10 random trajectories over the whole box, d + 1 points each.
Report μ* and σ per parameter for J and every g_i. Keep the 6-10 parameters that move anything; σ >> μ* flags
interaction or nonlinearity. For d = 20 that is ~200 candidates.

**Step B, constrained Bayesian optimisation.** One GP per output (J and each g_i), batch of 20 per round to match the
training machine, acquisition = Thompson sampling inside a trust region with feasibility-first ranking (SCBO, Eriksson
& Poloczek 2021) or constrained noisy EI (Letham et al. 2019). 10-15 rounds = 200-300 candidates. Stop when the best
feasible J has not improved by more than 0.01 m/s for 3 rounds.
- Why not SafeOpt itself: its machinery exists so that no unsafe point is ever evaluated. In simulation an unsafe
  evaluation costs 20 s, so restricting the search to the certified-safe set only slows it. What carries over is the
  model: GP for the performance, GPs for the safety functions, a known-safe start.
- Why not Kohl & Stone's finite-difference gradient: local, no constraints, needs a step size; fine as a baseline.
- Why not CMA-ES as the main tool: needs ~100 x d evaluations and gives no model. It is my fallback if GP fitting is
  a problem (no extra dependency: 60 lines of numpy), with feasible-first ranking.
- The GPs are also the presentation: response-surface slices and the active constraint at the optimum.

**Budget.** Fidelity F1 = 6 seeds x {0, 20 ms} 100 m dashes = 12 runs per candidate. The training machine does ~20
runs per minute, so ~100 candidates per hour: screening 2 h, optimisation 3 h. F2 for the best 5 distinct candidates
= the existing gate battery (36 fresh seeds x 0 / 10 / 20 ms, obstacle group on 6 noise seeds, payload, pushes).
Taking 5 to F2, not 1, is the guard against the winner's curse.

**Step C, pick with margin.** Final choice = best F2 candidate that keeps every buffer; if the optimum sits on a
constraint, back off along the GP's gradient of that constraint until the buffer holds.

**Step D, distil and measure retention.** Copy stage as now. Report retained fraction = (student - parent) /
(teacher - parent) per output. Then repeat A-D from the student (the generation loop).

## 3. The four papers: what we would really be using

1. **SafeOpt:** GP models of performance and safety with a safe starting point: yes. The safe-set expansion rule:
   no, and we should say so; it becomes the right tool only for tuning on the real robot.
2. **Kohl & Stone:** the problem statement (maximise speed of a parametrised gait from rollouts alone): yes. Their
   algorithm: only if we run it as the baseline.
3. **Morris:** yes, the actual elementary-effects design with μ* and σ (Campolongo's version). What we did before
   was a single one-at-a-time pass at one base point, which is not Morris.
4. **Expert Iteration:** the loop shape (an expert that is the apprentice plus an improvement operator; the apprentice
   imitates; repeat) matches. Their operator is tree search at every state; ours is an offline-optimised
   low-dimensional rule. "In the spirit of approximate policy iteration with an imitation step (ExIt, DAgger)" is
   honest; "we use Expert Iteration" is an overclaim.

## 4. Teacher -> student gap

- Measure it per rule family first (retention table from stages 48-57; we have the numbers, never tabulated).
- Hypothesis to test: input-space rules (parent evaluated at a shifted observation) are smoother functions of the
  observation than gated output offsets, so the student copies them better. If true, prefer them in the search space.
- Robustness: choose flat optima (Step C), not edges.
- Highest fidelity for the last 2-3 candidates only: a short copy (50 updates, ~8 min each) before the full stage.

## 5. Structure vs size

An optimiser does not invent a rule like "legs from a shown-wheels pass, wheels from the true pass". It can search a
uniform family, though: per speed band (3 bands) a bounded shift of each input channel the policy already reads
(command, own speed estimate, shown wheel speed, shown pitch, pose command) = 15 parameters, plus offset and stroke
gain for front / rear x thigh / calf = 8. Morris over these 23 would have found both `wshow` and `vbias`. That is the
searchable part of "structure", and the piece I would present as our own contribution: steering a trained policy
through its own input channels, with the steering found by constrained optimisation, then distilled.

## 6. Cheapest decisive experiment (< 1 day)

**Pilot 1 (forward-useful): the slope rule.** Parent m17a, rule `vbias` with 6 parameters (bias b, incline gate
s0 / s1, command gate c0 / c1, share of the biased pass in the wheel actions). J = mean peak over 15 / 25 deg x
commands 3-7; constraints: clearance >= 43 mm, wheel torque duty not above the flat sprint's, level ground unchanged.
Runs are 10 s, so 20 runs per candidate; ~150 candidates. Baseline = hand-picked b = 4 (15 deg 4.46, 25 deg 3.1-3.7,
clearance 38 mm). **Pass:** on fresh seeds the optimised rule beats b = 4 by >= 0.3 m/s mean peak at equal or better
clearance, or matches it with >= 10 mm more clearance. **Fail:** within noise of b = 4 -> hand-tuning was already at
the optimum for a 1-knob rule; then run pilot 2 before deciding.

**Pilot 2 (retrospective, flat speed):** parent m15, the six parameters of the m16f teacher (front-knee stroke,
rear-thigh stroke, rear-knee stroke, front and rear calf offsets, command bump). Baseline = the hand-found `v2`
teacher. Same pass rule on peak / 100 m time with the wheel-gap constraint.

## 7. Risks

- The optimiser exploits the simulator at a constraint edge: buffers, F2 on fresh seeds, obstacle group in F2.
- Time: 1-2 days of tool-building for an expected +0.03-0.15 m/s; worth it only because the same tool tunes the slope
  and yaw rules and gives the report its method.
- New dependency (GP library) on the training machine; fallback is CMA-ES in numpy.
