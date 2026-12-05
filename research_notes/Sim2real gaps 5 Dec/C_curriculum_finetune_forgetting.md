# C. Curriculum / staged vs all-at-once DR; avoiding forgetting when fine-tuning for robustness

Notes 5 Dec 2026. Nothing on this topic in `qdd_sim2real_literature.md`; team memory says drift-only fine-tunes
(m22b / m23 / m23b) failed with new failures elsewhere. "INFERENCE" = mine.

## Synthesis
- Fine-tune vs retrain: ADR (OpenAI) continued from checkpoints for months; Parkour-in-the-wild fine-tuned a
  distilled policy and extended it to a new terrain with <= 1 point regressions; from-scratch failed on its hard
  terrain. Wolczyk: fine-tuning loses skills in states the fine-tune does not visit; BC replay on parent states is the
  best retention tool for continuous control. Bjelonic / Li Cassie: zero-shot, no hardware fine-tune.
- Recipe elements with published support: (1) keep the parent's full task/terrain/command distribution and add the
  new perturbation as a small slice (Parkour: 3 % of samples); (2) critic warm-up with frozen actor, low initial std
  (Parkour); (3) BC/KL to the parent on parent-distribution states, decaying (Wolczyk); (4) widen the perturbation
  only while success stays >= a threshold (ADR t_H / DORAEMON alpha = 0.5) instead of a fixed wide range from the
  start (Fixed-DR 0 % real success in DORAEMON's PandaPush).
- Over-randomisation: HACL lost sim speed with wider DR (5.3 vs 5.45 m/s), DORAEMON's Fixed-DR failed to learn,
  Xie/Booster assert conservativeness. Evidence moderate (mostly one-off observations, not locomotion ablations at
  high speed).

## Sources

### Wolczyk et al. 2024, "Fine-tuning RL models is secretly a forgetting mitigation problem" (ICML spotlight), arXiv 2402.02868v3
URL: https://arxiv.org/html/2402.02868v3 (read chars 0-100k of 148k)
- Forgetting of pre-trained capabilities (FPC): fine-tuning degrades the model on "the state subspace of the
  downstream task not visited in the initial phase of fine-tuning" (abstract). Two mechanisms: state-coverage gap and
  imperfect-cloning gap (Sec. 2, Fig. 1).
- Retention methods (Sec. 2 losses):
  - EWC: sum_i F_i (theta*_i - theta_i)^2 (weight-space) - weakest overall.
  - BC replay: KL(pi*(s) || pi_theta(s)) on states from the PRE-TRAINING distribution (buffer of parent states)
    - best on Montezuma and on the continuous-control RoboticSequence (Meta-World, SAC).
  - Kickstarting (KS): same KL but on states visited by the CURRENT policy - best on NetHack, but fails when the
    forgotten states are not visited by the current policy (state-coverage gap).
  - Episodic memory (replay of old data) only for off-policy.
- NetHack coefficients: BC x2.0 no decay; KS x0.5 with decay 0.99998 per step (App. B.1).
- Headline (abstract): NetHack Human Monk best neural score raised from ~5K to >10K. (The summariser returned other,
  inconsistent numbers for Sec. 4; I only trust the abstract here.)
- INFERENCE for DHAV-Hy: the team's failed drift-only fine-tunes look like FPC: the fine-tune distribution (drift
  envs, top-speed dash) is narrower than the parent's (push, brake, uneven, turns), so behaviours in rarely-visited
  states (brake, push recovery, uneven) decay. The paper's remedy that fits PPO on-policy is a BC/KL term to the
  PARENT evaluated on states drawn from the parent's own rollouts across the full command/terrain distribution (BC
  replay), not only on the fine-tune states (KS). The team memory "Arm20g recipe blocks fine-tunes: anchors + stand
  BC cancel PPO steps" warns that too strong an anchor freezes learning -> decay the coefficient.

### Tiboni et al. 2024, DORAEMON "Domain randomization via entropy maximization" (ICLR), arXiv 2311.01885
URL: https://arxiv.org/html/2311.01885 (read 0-100k of 105k); code https://github.com/gabrieletiboni/doraemon
- Objective: maximise entropy of the DR distribution subject to in-distribution success rate >= alpha and a KL trust
  region between successive DR distributions (Eq. 3-4); Beta distributions per parameter; backup step if the
  constraint is violated (Eq. 6, Alg. 1). alpha = 0.5 in all main experiments (Sec. 5.2); eps tuned per env
  (0.005 / 0.01 / 0.05 shown, App. A.2).
- DORAEMON beats Fixed-DR "even when it converges to the same maximum-entropy distribution" -> authors attribute to
  an implicit curriculum (Sec. 5.2, Fig. 2).
- Sim-to-real PandaPush, 17 randomised params, 30 real rollouts (Table 1): success No-DR 13.3 %, Fixed-DR 0 % (all 10
  Fixed-DR seeds failed to learn), LSDR 46.7 %, AutoDR 26.7 %, DORAEMON 60 %.
- INFERENCE: manipulation, not locomotion; supports "grow the DR width while success stays above a threshold" over
  "full width from the start". For the team: an ADR/DORAEMON-style gate per weakness axis (drift amplitude, kp scale
  upper bound, tick-drop rate) that only widens while the dash / push / brake success stays >= a target.

### OpenAI et al. 2019, "Solving Rubik's cube with a robot hand" (ADR), arXiv 1910.07113
URL: https://ar5iv.labs.arxiv.org/html/1910.07113 (read 0-100k of 198k)
- ADR (Sec. 5, Alg. 1): start from calibrated values (zero-width ranges); pick a random parameter and a boundary,
  evaluate the policy with that parameter pinned at the boundary, buffer m results; average >= t_H -> widen by Delta;
  <= t_L -> narrow by Delta. Numeric p_b, t_L, t_H, m, Delta not given in the part read.
- Real-robot block reorientation (Table 3): manual DR 2.7 +- 1.1 successes; ADR Large 13.3 +- 3.6; ADR XXL 32.0 +- 6.4.
  Real performance rose with ADR entropy.
- Sec. 6.4: they "rarely trained experiments from scratch"; continued from checkpoints (policy + ADR state); used
  DAgger-style behavioural cloning (student matches teacher action distribution and value) to change architecture.
  Sec. 8.2: fixed-DR from scratch with larger entropy trained slower; ADR reached high sim2sim transfer faster.
- INFERENCE: strongest published evidence that continuing from a checkpoint while widening DR is viable at scale,
  provided the widening is performance-gated (boundary evaluation), not a jump.

### Rudin et al. 2025, "Parkour in the wild: ... multi-expert distillation and RL fine-tuning" (ANYmal D), arXiv 2505.11164v1
URL: https://arxiv.org/html/2505.11164v1
- Pipeline: 9 RL experts -> DAgger-like action-regression distillation into one student (avg -10.4 % vs experts) ->
  plain PPO fine-tuning with NO BC/KL term (Sec. 2.2-2.3, Table 4).
- What they did to stop the fine-tune wrecking the distilled policy (Sec. 2.3): Gaussian action noise during
  distillation; REDUCED initial policy std for fine-tuning; "conservative" RL hyper-parameters; CRITIC PRE-TRAINING
  with frozen policy weights before unfreezing. Values not given.
- Fine-tuning lifted e.g. Low wall 77.0 -> 99.9 %, scanned meshes 14.9 -> 94.9 % (Table 4); from-scratch on the hard
  terrain found no solution (Fig. 5).
- Extending to a new terrain by a second fine-tune: target 54.4 -> 92.4 %, old terrains changed <= 1 point (Climb down
  99.7 -> 99.6, Walk 100 -> 99.8, test meshes 94.9 -> 93.9). KEY recipe: train on ALL old terrains with the new one at
  only 3 % of samples; this beat training on the new terrain alone (Sec. 3.2).
- INFERENCE for DHAV-Hy: the team's drift-only fine-tunes put the new condition on a large share of envs; this paper
  says keep the parent's full distribution and add the new condition as a small slice, with a critic warm-up and a
  low initial std. Matches team memory "std freeze" and Discord "std < 0.3".

### Chen, Hu, Jin, Li, Wang 2022, "Understanding domain randomization for sim-to-real transfer" (ICLR spotlight), arXiv 2110.03239
URL: https://arxiv.org/pdf/2110.03239 (abstract / author page level only; theorems NOT read)
- DR modelled as a latent MDP; sharp sim-to-real gap bounds; per the first author's page, zero-shot transfer works
  under mild conditions when DR is combined with a MEMORY-AUGMENTED (history-dependent) policy. Evidence strength:
  theory, abstract-level reading only.
- INFERENCE: supports keeping/lengthening history when the varying quantity (delay) changes within an episode; a
  6-frame (120 ms) history can, in principle, see a delay that drifts every ~100 ms only barely.

### Li et al. 2024 Cassie (see A file): staged curriculum single task -> command randomisation -> dynamics randomisation
(Sec. VI-A); zero-shot hardware, no fine-tuning on hardware.

### Booster Gym (see A file) and Xie 2021 (B file): both assert over-randomisation yields conservative policies; Xie
recommends randomising only the parameters found sensitive in sim.
