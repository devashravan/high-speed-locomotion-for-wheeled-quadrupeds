# Reshape rewards, not inputs, to unlock DHAV-Hy gaits

Everything on this list can be attempted without touching the actor's inputs or outputs. In the 2025+ literature, the best-supported route to gait switching on a blind wheeled-legged robot keeps the clock out of the observation. The gait emerges from speed-normalised energy rewards, a terrain curriculum, proprioceptive history and a privileged critic. That holds for AER (ICRA 2025), FLORES (RA-L 2026), Patrizi et al. (2026) and ETH's Science Robotics 2024 controller, which is background. **Yang et al. (arXiv 2601.10723, IROS 2025) is the exception: an explicitly clock-based method.** Its deployed residual policy reads an 18-dim gait-phase block and depends on an external nominal-gait generator, so it cannot run under our contract. Its findings still transfer as reward design: drive forward, trot for yaw and lateral motion, use the nominal skid-steer wheel speed, and expect better push robustness from gait switching. For contact, the decisive ingredients are train-time only. CTBC shows that gating lift rewards on a simulator contact trigger is what makes blind curb climbing work: **without the trigger, 10 cm success falls from 100% to 60%, and 20 cm success from 86% to 2%**. Chamorro et al. show a privileged critic is essential. DHAV-Hy's critic already has both a height scan and wheel contact forces, so the stair stall more likely comes from the training terrain: isolated curbs 2 m apart, never a real staircase. For energy, the literature agrees that a large, linear energy penalty switched on early suppresses high-speed behaviour. The fixes are a bounded speed-normalised form (AER), a late ramp (LoComposition), and constraints in place of penalties (CaT, Lagrangian budgets). **No paper found shows a wheeled quadruped exceeding its wheel rolling limit by leg propulsion.** That makes the 3.44 m/s goal unexplored territory, and every recommendation for that regime below is an inference, not a published result.

## Clock-free gaits come from energy, terrain and history

Recent work on multi-gait RL splits into two families. Explicit-gait methods put a clock, phase, CPG state, contact reference or skill flag into the observation. AllGaits uses a CPG ([arXiv 2411.04787](https://arxiv.org/abs/2411.04787)). Humphreys and Zhou's **Nature Machine Intelligence 2025** paper feeds a 16-value contact and foot-position reference ([Nature](https://www.nature.com/articles/s42256-025-01065-z)). Ding et al. feed sin(2πφ) per leg plus phase offsets ([arXiv 2510.10455](https://arxiv.org/html/2510.10455v1)). MUJICA uses a skill indicator on a Go2-W ([arXiv 2605.13058](https://arxiv.org/abs/2605.13058)). All of these violate our contract at deployment. Implicit methods have no clock anywhere, and on wheeled-legged robots they produce the strongest hybrid roll-or-step results.

The cleanest legged example is **AER (Liang et al., ICRA 2025)**. Its observation is gravity, command, joint states, previous action and a 30-step history, with no phase input ([arXiv](https://arxiv.org/abs/2403.20001)). A single bounded energy reward, R_en = exp(−Σ|τ||q̇| / (1000|v_x| + 500|ω_z|)), enters as R = (R_motion + 1.0·R_en)·exp(−R_aux). On a real Go1 this produced a four-beat walk below 0.4 m/s, a two-beat walk from 0.4 to 1.1, a trot from 1.1 to 1.7 and a fly-trot above 1.7 m/s ([AER HTML](https://arxiv.org/html/2403.20001v2)).

The wheeled-legged evidence points the same way. **FLORES (RA-L 2026)** drives by default, senses a stair stumble proprioceptively through a HIM history encoder (53 dims × 13 frames) and switches to walking, with no clock, mode flag or air-time term ([arXiv HTML v2](https://arxiv.org/html/2507.22345v2)). **Patrizi et al. (2026, RA-L per DOI, not confirmed)** state that "no clock-based information is required". Their only energy shaping is a CoT reward (weight 0.1, positive power normalised by m·g·‖ξ_cmd‖), which brings Centauro's hybrid CoT to ≈0.12, against ≈0.35 when legged only ([arXiv HTML](https://arxiv.org/html/2603.10878)). ETH's Science Robotics 2024 controller (background) removed the CPG altogether. It learned to drive on flat ground and to trot on stairs, and reached **5.0 m/s with mission CoT 0.16** ([arXiv HTML](https://arxiv.org/html/2405.01792)). Matsuzawa et al.'s Go2-W shows periodic foot lifting during rolling with no air-time reward and no phase. They attribute it to EMA-filtered inputs, which our layout cannot add, but their leg_effort_std term (−0.03) is reusable as-is ([arXiv HTML](https://arxiv.org/html/2606.21387v1)).

Our 6-frame stateless actor imposes one real limit. Six frames cover 0.12 s, while a 0.8–1.2 Hz gait has a period of 0.8–1.25 s, so the network cannot count time. Any periodicity must be a limit cycle closed through the body's own state: joint positions and velocities already encode where each leg is in its swing. The papers above support this. FLORES works with 13 frames, the Go2-W rough policy with 2, and an unverified snippet from a fault-tolerant-gait paper reports the largest gain going from H = 1 to H = 2 ([arXiv 2608.07328](https://arxiv.org/pdf/2608.07328)). Even so, every clock-free success cited uses either more history than ours (AER 30, FLORES 13) or a recurrent student (ETH). That is the main reason to try a longer history.

One idea is missing from the literature. No 2025+ quadruped paper distils a clock-conditioned teacher into a clock-free student. The only examples are humanoid ones (STRIDER, [arXiv 2609.23483](https://arxiv.org/pdf/2609.23483); [arXiv 2512.07464](https://arxiv.org/pdf/2512.07464)). Such distillation is contract-compatible but unvalidated for our robot class.

### Yang et al.'s gait selection transfers as findings, not as a controller

Yang et al. is a verified IROS 2025 paper ([IEEE Xplore](https://ieeexplore.ieee.org/document/11246912/)). It modifies a Go1 into a 16-DoF wheeled quadruped and runs a four-part hierarchy ([arXiv HTML](https://arxiv.org/html/2601.10723v1)):

| Component | What it does |
|---|---|
| Power predictor | Forecasts the 1 s power cost of each of three gaits from the observation. |
| Gait selector | Picks gait i with probability ∝ exp(−p_i/τ), with τ annealed from exploration to exploitation. |
| Nominal-gait generator | Produces Hermite-spline swing trajectories plus a nominal wheel speed v = −(v_x − d·ω)/R. |
| Residual PPO-style policy | Outputs phase, foot-position and wheel-speed residuals on top of the nominal gait. |

The gait library contains three gaits:

| Gait | Phase offsets | Swing duty | Frequency |
|---|---|---|---|
| Drive | [0,0,0,0] | 0 | 0 Hz |
| Trot | [0,0.5,0,0.5] | 0.4 | 1.2 Hz |
| Walk | [0,0.25,0.5,0.75] | 0.225 | 0.8 Hz |

The rewards are standard. Tracking terms are exp(−4·err²) at weights +2 (x), +2 (y) and +3 (yaw). Energy is ‖τ·q̇‖² at −1e−5 and torque² at −1e−5, with a residual penalty of −0.3 and collisions at −2. The reported results are **up to 35% less energy** than fixed-gait baselines and **push success of 100% against 84.3% without switching** at 0.5 m/s pushes. With lateral commands at 0.7 m/s pushes, success is **91.7% against 26.5%** for the baseline. On hardware the policy drives forward and trots for yaw and lateral motion.

The method relates to our problem in three ways. First, the deployed form is incompatible: the phase state lives outside the network, the actor reads an 18-dim gait block, and the output is IK foot residuals. Second, the energy gains come mainly from selecting pure driving whenever possible, not from the tiny −1e−5 reward weight. That matters because a clock-free wheeled policy reaches the same "drive by default" behaviour on its own (ETH, ATRos, FLORES). Third, three pieces transfer directly. The nominal skid-steer wheel speed is already implemented as stage 4 of our Phase3 config. The "trot for lateral and yaw" finding supports the existing clock-free `lateral_trot_sync` reward. Yang holds an airborne wheel at its previous speed to save energy, and that can become a train-time penalty on airborne wheel acceleration.

Yang's power predictor can live as a critic-side or auxiliary head without touching the actor. Its Boltzmann gait sampling could drive a clock-conditioned teacher for distillation, but as noted above no quadruped evidence supports that route. Yang's evaluation stopped at **v_x ≤ 1 m/s and ω ≤ 0.7 rad/s**, so none of its energy findings speak to the 3+ m/s regime. Yang's group (Xu Yang, Yilin Mo) also published a proprioceptive external-force estimator that carried an 8.5 kg payload on a Go1. It is relevant to the 250 N push and 10 kg goals and is compatible as an internal estimator ([arXiv 2609.34222](https://arxiv.org/abs/2609.34222v1)).

## Contact reflexes are trained on privileged triggers and deployed implicitly

Every blind policy reviewed detects contact implicitly at deployment. A wheel-velocity tracking error, a joint-position error against the last action target, or a pitch-rate spike appears in the history and is decoded by the network. All of these signals are already in our 360-dim input. Explicit sensing appears only at train time, as simulator contact forces in rewards, triggers and the critic, or as supervised auxiliary heads.

**CTBC (preprint, arXiv 2509.02986)** gives the best quantitative recipe for "wheel hits curb, lift the leg" ([arXiv HTML](https://arxiv.org/html/2509.02986)). It defines a trigger: horizontal wheel contact force above about 30 N in all 3 frames of a sliding window. The trigger gates target-position tracking (0.8), feet air time (2.0), feet contact number (2.0) and feet clearance (2.0). Alongside these, CTBC uses collision −50, contact forces −5, opposite base velocity −40, orientation −12, base height −20 and wheel spin −5. A feedforward lift, a_ff = A(1 − cos(2πt/T)) with T = 0.6 s on hip and knee pitch at a 1:2 ratio, is linearly annealed to zero during training.

The ablation separates the two ingredients:

| Variant | 10 cm success | 20 cm success |
|---|---|---|
| Full CTBC | 100% | 86% |
| Without feedforward | 96% | 58% |
| Without contact trigger | 60% | 2% |

**For a 10 cm target, the trigger gating is what matters, and the feedforward is nearly irrelevant.** CTBC is a biped, so a quadruped needs a per-leg trigger and reweighting.

Our existing `lift_limb_on_face_contact` (weight 0.5) differs from CTBC in two ways, per `xterra_loco/mjlab/tasks/velocity/mdp/go2_parity_rewards.py`. It fires only when the robot is also stalled, and it pays upward limb velocity, not clearance, air time or contact-number terms. A robot that meets a curb at speed and is not yet stalled gets no lift guidance. The reward also stops the moment the face contact ends, while CTBC's lift window lasts 0.6 s.

**Chamorro et al. (ICRA 2024, background)** remains the strongest evidence for the privileged critic. With no history at all, blind wheeled-legged step climbing reached **93.2% at 14 cm, and 0.3% without critic privileges** ([arXiv HTML](https://arxiv.org/html/2402.06143)). The same paper warns that high simulated friction teaches the robot to climb by gripping the step face with the wheel, which fails on real tyres. Our critic already includes a 187-ray height scan, foot contact and contact forces (`env_cfgs.py`), so this ingredient is present.

The stair failure has a more specific explanation. Our Phase3 stage-2 terrain is an inverted pyramid of curbs with a **2 m tread** (`phase3_env_cfg.py`, `_STEP_TREAD = 2.0`). The policy has never had to step again while still recovering from the previous step. The Go2-W paper shows the difference: its flat policy cleared 10 cm single steps but not a 13 cm staircase, while the rough policy, trained with stairs and only 2 frames of history, managed single steps up to 24 cm and the 13 cm staircase up and down ([arXiv HTML](https://arxiv.org/html/2606.21387v1)). FLORES (15 cm), ATRos (13 cm) and MoE-Loco (5–15 cm, IROS 2025) all trained on real stair geometry ([ATRos](https://arxiv.org/html/2510.09980v1), [MoE-Loco](https://arxiv.org/html/2503.08564v1)). The evidence says terrain geometry and reward gating matter more than history for 10 cm obstacles. A short window is still a plausible secondary cause: CTBC's lift lasts 0.6 s, five times our 0.12 s window.

Two more train-time tools are well documented. A stumble indicator, −1.0·any(‖f_xy‖ > 4|f_z|) in MARG and −2.0·Σ𝕀(‖f_xy‖ > 5|f_z|) in ULC, gives a mild, cheap penalty ([MARG](https://arxiv.org/pdf/2509.20036), [ULC](https://arxiv.org/pdf/2507.06905)). Supervised auxiliary heads trained on proprioceptive history are the other. Ji et al. 2022 (background) predicted contact probability and foot height ([arXiv](https://arxiv.org/pdf/2202.05481)). SWAQ (preprint) reconstructs next-step velocity, the clean observation and a height scan; it reached terrain level 5.54 against 4.15 for a blind MLP, though with an LSTM actor that our contract rules out ([arXiv HTML](https://arxiv.org/html/2608.30883)). PROBE regresses obstacle pose from torque and motion history ([arXiv](https://arxiv.org/abs/2505.11848)).

For the payload and push goals, longer slow context helps. VPIES (**RA-L 2026, verified**) pairs a short reactive window with a long phase-consistent one under a KL-annealed privileged scaffold and reports about 20% better out-of-distribution robustness ([OpenAlex](https://api.openalex.org/works/doi:10.1109/LRA.2026.3666686)). Its window lengths sit behind a paywall. Recurrence and LocoFormer-style long context are excluded by the stateless contract. A longer term-major history fed to a two-branch or 1D-CNN encoder inside the single actor is the compatible approximation.

## A linear CoT penalty fights the only thrust available above 3.44 m/s

Our current term, −w·Σ₁₆[τq̇]⁺/(m·g·max(|v_cmd|, 0.5)), is essentially ETH's published CoT_mech: positive-only, wheels included, speed-normalised ([arXiv HTML](https://arxiv.org/html/2405.01792)). The notes also suggest it is a faithful proxy for a P/(m·g·v) score. What separates it from the better-behaved published forms is that it is linear, unbounded and present from the start of training.

The pitfall literature is consistent. In AER, α_en = 1.5 made output velocity "drop to zero" above 1.9 m/s commands, while α_en ≤ 0.5 gave bouncing gaits ([AER HTML](https://arxiv.org/html/2403.20001v2)). ECO (T-ASE 2026, humanoid) reports that low penalty coefficients failed to cut energy and high ones caused falls ([arXiv HTML](https://arxiv.org/html/2602.06445)). In ITMO's work, AER at α = 0.5 on AlienGo produced a crouched, unstable posture ([arXiv HTML](https://arxiv.org/html/2610.10297)). Even a well-ramped energy term in LoComposition cost terrain level, 3.72 against 3.11 ([arXiv HTML](https://arxiv.org/html/2606.15896)).

The physics explains why our 3.55 m/s gait was so fragile. Above the 3.44 m/s rolling limit, extra thrust can come only from leg pushing or from wheel slip. ETH measured leg power during pure driving at about 0.01 CoT, so any leg push multiplies power. A linear energy penalty therefore pushes hardest against exactly the behaviour that delivers top speed, and a full slip penalty removes the other mechanism. The current Phase3 config has already restricted slip to sideways scrub and halved the energy weight to −0.05 (−0.1 at stage 5), per `phase3_env_cfg.py`. Whether model_4299 was trained under that setting is not established here.

The literature offers four mitigations that need no change to the actor.

**Bounded form (AER).** w·exp(−P/(σ·(|v_x| + 0.5|ω_z|))) saturates, so its gradient vanishes at high power, and AER reports low sensitivity to α. One caution comes from my own scaling. AER's σ_x = 1000 W/(m/s) on a ~12 kg Go1 equals about exp(−CoT/8.5). A wheeled robot's CoT of 0.1–0.3 would then sit almost flat at 0.96–0.99. **σ should be rescaled to the wheeled CoT range, for example exp(−CoT_cmd/0.3), not scaled up by mass.** The bonus should also be multiplied by a tracking kernel, so that standing still cannot earn it.

**Ramp-in (LoComposition, preprint).** λ_E(k) = 0.008·min(k/12000, 1) on Σ|τq̇|. Combined with CaT for operational limits, this gave a simulated CoT of 0.28 against 1.18 without energy, and 0.34 when the same limits were penalties ([arXiv HTML](https://arxiv.org/html/2606.15896)).

**Constraints.** CaT gave 15× fewer torque-limit violations than penalties in LoComposition. ECO's PPO-Lagrangian energy budget (λ₀ = 0, multiplier lr 1e−3, budget b = 60–80 J, cost discount 0.90) used **1.75 W against 3.91 W** for a tuned penalty at the same speed on a real humanoid ([arXiv HTML](https://arxiv.org/html/2602.06445)). ECO prints the multiplier update with an apparent sign typo. ROGER (RSS 2025) adapts the reward-to-penalty gain online ([arXiv](https://arxiv.org/abs/2510.10759)).

**Honest actuators.** BP2 (RA-L 2026) reached 13.2 m/s only after refining its actuator torque-speed model to prevent "non-physical policy exploitation". It added adaptive command scheduling near the achievable frontier ([arXiv](https://arxiv.org/abs/2609.13289)). Our linear BLDC droop belongs to that class of model. If it is optimistic, a leg-push gait found in simulation will not survive hardware.

No 2025+ paper models electrical or copper loss in the reward. Yang's small torque² term is the cheapest stand-in, and nobody has validated it against measured power. No paper reports the speed cost of an energy term above 3 m/s on a wheeled robot. The idea of gating energy off near the rolling limit, or giving it a budget that rises with commanded speed, is therefore my inference. It follows from the AER collapse and the ECO budget results.

## Applicability under the fixed deploy contract

| Method (source) | Actor I/O change? | Train-time only | Concrete formula / weight | Evidence quality |
|---|---|---|---|---|
| Bounded speed-normalised energy (AER) | None | Reward | exp(−Σ\|τ\|\|q̇\|/(1000\|v_x\|+500\|ω_z\|)), α = 1.0, multiplicative with motion reward | ICRA 2025, verified; legged Go1 only |
| Energy ramp + CaT limits (LoComposition) | None | Reward schedule, termination scaling | λ_E = 0.008·min(k/12000, 1); CaT p_max = 0.25 | Preprint 2026 |
| CoT reward, clock-free hybrid (Patrizi) | None | Reward | w = 0.1, positive power / (m·g·‖ξ_cmd‖) | arXiv; RA-L DOI unconfirmed |
| Lagrangian energy budget (ECO) | None | Runner (cost critic, λ update) | b = 60–80 J, β = 1e−3, γ_c = 0.90 | T-ASE 2026, verified; humanoid at 0.1–0.2 m/s |
| Contact-triggered lift rewards (CTBC) | None | Reward gate from sim forces, annealed feedforward | 30 N × 3 frames; air time / contact number / clearance 2.0 each; T = 0.6 s | Preprint; biped |
| Privileged critic + stairs curriculum (Chamorro, Go2-W, FLORES) | None (critic already privileged) | Critic, terrain | 93% vs 0.3% with/without privileged critic | ICRA 2024 background; Go2-W preprint; FLORES RA-L 2026 |
| Stumble indicator (MARG/ULC) | None | Reward | −1.0·any(‖f_xy‖>4\|f_z\|) or −2.0·Σ𝕀(>5\|f_z\|) | Preprints |
| Longer history / dual-timescale encoder (FLORES, VPIES) | History length only | — | FLORES 13 frames; VPIES windows unknown | RA-L 2026 both; VPIES details paywalled |
| Auxiliary heads: contact, height, force (Ji, SWAQ, Wang) | None if internal or stripped | Supervised loss | PPO + λ·‖W(y−ŷ)‖² | Background RA-L 2022; preprints |
| Leg-effort balance (Go2-W) | None | Reward | leg_effort_std −0.03 (EMA 0.975) | Preprint |
| Yang power predictor as critic/aux head | None | Auxiliary | 3-way power over 1 s; architecture unstated | IROS 2025, verified |
| Yang nominal gait + phase residual policy | **Yes (18-dim gait block, external clock)** | — | — | Not applicable |
| Clock teacher → clock-free student | None for student | Teacher, DAgger | — | No quadruped evidence |
| EMA input features (Go2-W, Irie) | **Yes (new terms)** | — | — | Not applicable |
| LSTM / Transformer-XL actors (SWAQ, LocoFormer) | **Yes (recurrent state)** | — | — | Not applicable |

One engineering note on history length. The actor is term-major with frames ordered oldest to newest, so going from 6 to 12 frames inserts six older columns inside each term block, and the estimator's window changes with it. If the old first-layer weights are copied onto the newest 6 frames and the new columns are zero-initialised, the extended network starts out functionally identical to model_4299, which permits a warm start. This is my inference about the codebase and is not drawn from a paper.

## Staged plan, cheapest and best-evidenced first

| Stage | What to try | Why (evidence) | Contract impact |
|---|---|---|---|
| 0. Measure | Build a CTBC/Chamorro-style success table for model_4299: 6–14 cm curbs and 10–15 cm stairs, at several approach speeds and yaw angles, plus 250 N pushes with and without 10 kg. Also check the BLDC droop envelope against the motor datasheet. | Per-height tables are the only rigorous blind-climbing metric in the literature (CTBC, Chamorro). BP2 shows actuator fidelity decides whether top speed is real. | None |
| 1a. Energy reshape (speed) | Replace the linear CoT with a bounded, tracking-gated bonus, exp(−CoT_cmd/σ) with σ ≈ 0.3 tuned. Ramp it over the last ~30% of training, after the speed curriculum peaks. Fade its weight to zero for \|v_cmd\| above ~3.2 m/s. Keep slip lateral-only. | AER's bounded form and collapse at high α; LoComposition's ramp; the 3.55 → 3.08 m/s regression. The gating above 3.2 m/s is untested inference. | None |
| 1b. Stairs (parallel run) | Add a stairs column with 0.25–0.35 m treads and 4–12 cm risers next to the 2 m curbs. Change `lift_limb_on_face` to a CTBC trigger (≥30 N horizontal for 3 frames, latched about 0.6 s, no stall requirement), gating clearance and air-time rewards per leg. Add a stumble indicator at about −1. Cap friction randomisation. | CTBC trigger ablation (10 cm: 100% vs 60%); Go2-W flat-vs-rough stairs result; Chamorro friction warning. | None |
| 2. History 6 → 12 | Warm-start with zero-initialised older-frame columns. Optionally split the encoder into a recent and a full window. | FLORES climbs 15 cm stairs at 13 frames; AER uses 30 steps for clock-free gaits; VPIES dual-timescale gives about 20% OOD gain. History is not the main lever (Go2-W climbs at 2 frames). | History length only |
| 3. Auxiliary estimator targets | Add per-wheel face-contact, contact probability, a few height samples and external force to the existing concurrent estimator's targets. | Ji 2022, SWAQ (+33% terrain level over a blind MLP), Wang 2026 force head (8.5 kg payload). | None if internal |
| 4. Constraints if tuning stalls | Move torque, joint-limit and slip limits to CaT. If CoT and speed still trade off badly, add a Lagrangian CoT budget that rises with \|v_cmd\|. | LoComposition (15× fewer violations, lower CoT); ECO (2.2× less power than the tuned penalty). | None (runner change) |
| 5. Gait polish | Keep `lateral_trot_sync` and extend its gate to yaw commands and lateral push recovery. Add leg_effort_std −0.03 for hip load under the 10 kg payload. Add a Yang-style power head to the critic. Only then consider a clock-teacher → student distillation. | Yang (trot for yaw and lateral; switching lifts push success 84 → 100%); Go2-W hip heating; no quadruped distillation evidence yet. | None |

## Conclusion

Under this contract, the deploy-time network is fixed and everything else is negotiable. The literature supports putting all gait, contact and energy intelligence into the reward, the critic, the terrain and auxiliary losses. Yang et al. are most useful as a demonstration of what the energy-optimal gait map looks like for a wheeled quadruped: roll forward, step for yaw and lateral motion. Their machinery is not the part to borrow. Two of model_4299's limitations trace to specific, fixable training choices more than to the blind contract itself. Stairs were never in the training terrain, and the lift reward waits for a stall.

The genuinely open problem is the top-speed regime. Every energy-gait result in the literature sits below 2.5 m/s, and no wheeled-legged paper reports leg-assisted propulsion past its rolling limit. Exceeding 3.44 m/s with low CoT is therefore a novel result, not a replication. Energy terms should be treated there as a speed-dependent budget rather than a fixed penalty, and every apparent gain should be validated against an honest actuator envelope before it is trusted.
