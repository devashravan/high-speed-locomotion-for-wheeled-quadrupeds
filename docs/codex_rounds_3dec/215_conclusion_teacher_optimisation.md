# 215 — Joint conclusion: optimising the teacher rules (Claude + Codex, 3 Dec)

Inputs: `213_claude_plan.md`, `213_codex_plan.md` (independent plans), `214_claude_attack.md`, `214_codex_reply.md`
(the brawl), `213_literature.md` (39 verified papers). Nothing has been run or trained for this yet.

## 1. Does it benefit us?

- **Report / presentation: yes.** A designed experiment with stated bounds, seeds, gates and a hand-tuned comparator
  is a method we can describe and reproduce. It is worth doing even if the answer is "hand-tuning was already close".
- **Model, flat sprint: probably not.** Budget zero on the submitted model; +0.02-0.05 m/s after training would be a
  good outcome. Evidence: on m15, three variants next to the hand-tuned teacher `v2` moved the peak by only +0.015
  to +0.035 m/s (`tools/local_dash_w.txt`), and one lost 0.07 s at 20 ms delay. Past jumps of several tenths came
  from new rules, not from better sizes of old ones. No broad sprint search on m17a now.
- **Model, new rules: yes, here it pays.** The slope rule was picked by hand from one seed (bias +4 m/s). It gives
  15 deg 2.3 -> 4.4 m/s but sits on the clearance floor (38.4 mm), clips the wheel torque often, and has one extra
  obstacle self-contact (`mixed_s1_n1`) that m17a does not have. So the hand point is not yet acceptable, and its
  other five parameters (where the rule switches on) were never searched.

## 2. What each side conceded

- **Claude conceded:** the speed estimate (+0.03-0.15 was too high); rare events (contacts, obstacle fails) cannot be
  modelled by a surrogate and must be audited directly; "retention 70 %" was one data point; the 23-parameter
  input-space family could not have found our two best rules as specified, so that claim is dropped; a large
  Bayesian-optimisation search and a new library are not yet justified; 43 mm clearance was my own buffer, not a rule.
- **Codex conceded:** its m15 pilot with training runs is dropped (a parent two stages back, GPU better spent on the
  slope model); its 30-setting cap was a judgment call, the search budget should follow cost; its 3 x 3 grid on two
  chosen sprint knobs is still partly hand-picked and only answers "do these two interact".

## 3. The method we adopt

For any NEW rule, on the current parent:
1. **Define the box.** Every parameter of the rule, with bounds, around exact identity (rule off = parent).
2. **Screen (Morris / Campolongo).** Random one-step-at-a-time trajectories across the whole box (8 trajectories x
   (parameters + 1) settings). Report the mean effect, μ* and σ of each parameter on speed and on every continuous
   margin (clearance, wheel gap, wheel target, torque duty). The test panel must include conditions where each
   parameter can act (for the slope rule: intermediate inclines and obstacles, not only 15 / 25 deg).
3. **Local design on the parameters that matter** (3 x 3 or face-centred composite), quadratic response surface per
   output (Box & Wilson), checked against extra measured points. Constrained Bayesian optimisation (noisy expected
   improvement, Letham et al. 2019) only if useful variation remains and the fit predicts well.
4. **Choose a measured setting with reserve** in the tightest gate, never a model-predicted one. Hard events
   (fall, self-contact, obstacle loss) veto a candidate whatever its speed.
5. **Fixed seeds for comparing, fresh seeds for deciding.** Same seeds for every candidate and the parent during
   the search; a second seed block for the shortlist; ONE finalist frozen before the full fresh-seed battery.
6. **Copy stage, then a retention table:** parent, hand-tuned rule, optimised rule, student; speed and every margin.
7. **Claim only** "best validated setting in the tested box", with the hand-tuned point on the same panels.

## 4. What we run (awaiting the team lead's go)

- **A. Slope rule on m17a (the worked example; its result ships as the teacher of m18s).** Six parameters: bias,
  incline ramp start / end, command ramp start / end, share of wheel action from the unbiased pass.
  Screen 56 settings, then the local design, then qualification, then one copy stage. Comparators on every panel:
  m17a and the hand point b = 4. Evaluator time: roughly 3 h on the laptop for the screen (20 min on the training
  machine), 1 h for the local design, ~1 h qualification.
- **B. Sprint, teacher-only, optional and cheap:** Codex's 3 x 3 on m15 (front-knee stroke x calf trim, 132 dashes)
  for the report's "was hand-tuning near the optimum" figure. No training runs from m15.
- **C. Deferred:** a search for new rules through the policy's input channels, only when a validated parent has a
  documented failure and a plausible intervention; one channel family at a time.

Decisions needed from the team lead: (i) go for A (and B); (ii) the hard body-clearance floor on slopes
(38 mm proposed; the flat sprint runs at ~42 mm); (iii) laptop or training machine for the screens.

## 5. How to cite (method actually used vs related work)

| Paper | Honest use |
|---|---|
| Morris 1991; Campolongo et al. 2007 | METHOD, once step 2 is run: elementary-effects screening, μ* and σ |
| Box & Wilson 1951 | METHOD: designed local experiments and response surfaces (step 3) |
| Letham et al. 2019; Gardner 2014; Gelbart 2014 | METHOD only if the constrained-BO batch in step 3 is actually run |
| Ng & Jordan 2000 (PEGASUS); Pearce et al. 2022 | METHOD: fixed paired seeds (common random numbers) |
| Ross et al. 2011 (DAgger); Schmitt et al. 2018 | METHOD: teacher labels on the student's own rollouts, with PPO |
| SafeOpt 2015 / 2023 | RELATED: its safe-set rule exists for hardware, where a bad query is costly; in simulation failed queries are allowed and informative. Do not say "we use SafeOpt". |
| Kohl & Stone 2004; Lizotte 2007; Calandra 2016; Gehring 2016 | RELATED: gait parameters tuned from rollouts (finite-difference gradient, GP, CMA-ES) |
| Expert Iteration 2017; AlphaGo Zero 2017 | RELATED: improve-then-imitate loop. Ours = "iterative teacher optimisation and on-policy distillation"; their expert is a tree search at every state, ours one rollout-tested rule. |
| Yu, Liu, Turk 2019; Yu et al. 2020 | CLOSEST precedent for the search step: a few scalars feeding a frozen policy, searched by CMA-ES / BO |

No paper found does the whole loop (search a hand-written low-dimensional correction around a trained locomotion
policy under constraints, distil it, repeat). That combination is what we can present as ours.
