# 233 — Claude's independent literature search and fix plan: drifting actuator delay

Written before reading `233_codex_plan.md`.

## Part A — literature

### C1. Li, Peng, Abbeel, Levine, Berseth, Sreenath — "Reinforcement Learning for Versatile, Dynamic, and Robust Bipedal Locomotion Control", IJRR 2025 (arXiv 2401.16889; abstract + secondary summary read)
- **What:** Cassie; compares memory designs for RL locomotion policies: short I/O history only, long I/O history
  (2 s at 33 Hz) through a 1-D CNN, both, and LSTM. The policy must adapt online to unmodelled dynamics and delays.
- **Numbers / findings:** for non-recurrent policies, giving BOTH a long and a short input-output history consistently
  improved learning and robustness; the LSTM gained little from it; MLPs suit short histories, long sequences need a
  temporal encoder.
- **What we take:** our policy sees 6 frames = 0.12 s, less than half a sprint stride (~0.3 s). A delay change shows up
  as a change in how joints follow the targets over a stride; with 0.12 s the policy can barely tell "the delay
  grew" from "this stride is different". A dual history (keep the 6-frame input, add a downsampled ~0.5-1 s history
  through a small temporal encoder) is the architectural fix. Cost: new input size, so a new network distilled from
  m22 (DAgger), not a fine-tune.

### C2. Sandha, Garcia, Balaji, Anwar, Srivastava — "Sim2Real Transfer for Deep RL with Stochastic State Transition Delays", CoRL 2020 (full text read earlier)
- **What / numbers:** delay randomisation alone degrades under varying delay; adding the delay as an input
  (time-in-state) fixed it (real car 20 / 17 / 13 vs 11 / 7 laps of 24 at 20 / 60 / 100 ms).
- **What we take, adapted to "no measured delay":** the policy cannot be told the delay, but it can be TRAINED TO
  ESTIMATE it. Our actor already has an estimator head (HIM-style, predicts body velocity from history); add the current
  actuator lag as a supervised estimator target in simulation (privileged label, available in training only) and feed
  the estimate to the actor. This makes "delay just grew" an explicit internal signal instead of something the MLP has
  to discover. Needs the longer history of C1 to be estimable within a stride.

### Runners-up
- Ramstedt / Bouteiller et al., "Reinforcement Learning with Random Delays", ICLR 2021 (arXiv 2010.02966): random action
  + observation delays; DCAC uses known delays; motivates delay-aware training, but needs delay values.
- Wikman, Proutiere, Broman, "Adaptive Reinforcement Learning for Unobservable Random Delays", ICML 2026 (arXiv
  2506.14411): time-varying, unobservable delays; the agent emits actions for several possible delays and an
  interaction layer applies the right one; outperforms fixed-max-delay approaches. Not usable for us (needs an
  actuator-side layer), but confirms that worst-case (max-delay) conservatism is a poor fix.
- Dai, Liu, Tang, Machines 2026 (wheel-legged, per-tick delay with hold): already in m22's design.
- "Real-Time Robot Execution with Masked Action Chunking" (REMAC, arXiv 2601.20130): tests fluctuating and "spiky"
  delays (10 % of steps at max); a good test protocol to add (spike cell).
- Integration of RMP with whole-body control, arXiv 2210.03713 (Mini Cheetah self-collision avoidance vs CBF / APF):
  self-collision as a reactive constraint; for us a hinge on same-side wheel distance is the RL analogue.

## Part B — fix plan, cheapest decisive test first

| # | fix | expected effect | risk (speed / clean cells) | cost | decisive test |
|---|---|---|---|---|---|
| 1 | **Targeted fine-tune from m22**: drift only on SPRINT rows (cmd > 5.5, straight, flat), ~20 % of envs (not 60 %), delay jumps biased to rises (0 -> 15-20 ms) held 60-200 ms; on those rows a physics-rate hinge on the same-side wheel distance (penalise below ~220 mm) and copy weight x0.1; every other row fully anchored to m22 (copy x1, no drift) | fewer touches where they happen, clean cells protected by the anchor (m22b broke them by drifting 60 % of all rows with weak copy) | low if the anchor holds; the hinge may change the sprint stride -> paired dash check | 1 run, ~35 min + eval | drifting tau 100 / 500 dash / push / brake on seeds 0-11 + 36 paired dashes + clean cells |
| 2 | **Rule teacher (SSD)**: detect a delay rise from the policy's own signals (target-to-joint gap of thighs / calves vs its recent average) and, for one stride, shorten the stride / widen the same-side gap | direct, explainable | the bang-bang sprint has a large normal gap (1.4 rad p99): the signal may be buried; false triggers cost speed | probe ~1 h (measure the signal first) | does the gap signal separate "delay just rose" from normal strides on traces? only then build the rule |
| 3 | **Dual history + delay estimator** (C1 + C2): add a downsampled 0.5-1 s history and a supervised lag estimate | the principled fix: the policy knows the delay changed | new network (DAgger distil from m22), deploy input changes, hours of work, risk to everything | 1-2 days | first a sim-only probe: train a small regressor on m22 traces to predict the lag from 6 vs 25 frames; if 6 frames cannot predict it and 25 can, the architecture is the bottleneck |
| 4 | accept and document | none | none | none | — |

**Recommended path:** run #1 now (cheap, targets the exact mechanism with the m22b lesson applied), and in parallel
the two cheap probes that decide #2 and #3 (does a proprioceptive signal reveal a delay rise; can 6 frames predict
the lag at all). Gates for any candidate vs m22 on the same seeds: drifting-delay touches clearly fewer (both tau);
no new failures in nominal / per-step jitter / fixed 20 ms / uneven / blocks cells; 36 paired dashes at 0 / 20 ms not
slower; nominal same-side gap not smaller than m22's 189 mm; battery not worse.
