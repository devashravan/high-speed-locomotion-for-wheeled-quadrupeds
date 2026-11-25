# Findings and suggestions

**Project:** DHAV-Hy / DHAV-1W blind high-speed wheeled-quadruped locomotion  
**Evidence convention:** `[SOURCE]` = directly supported by an opened publication/document; `[INFERENCE]` = reasoning from the project report and/or source; `[SPECULATION]` = unverified mechanism or hypothesis.  
**Project-data rule:** All project measurements below are copied from `REPORT_stage_analysis.md`; each is attributed to its section. No new project measurements are asserted.

## 1. Executive summary

1. [INFERENCE] The flat-speed ceiling is not explained by wheel speed alone: wheel rim contribution is 3.22–3.30 m/s and leg contribution 1.76–2.23 m/s (Sections 7.2, 12.4, 15).
2. [INFERENCE] `clear model_6800` is the best balanced starting checkpoint: 85/93 passes, 5 self-collision runs, 6 falls, and 19/27 passes in E+H as reported in Section 4.1.
3. [INFERENCE] `clear model_6000` is an important alternative: 87/93 passes, 6 self-collision runs and 4 falls (Section 4.1). Keep both for selection.
4. [INFERENCE] Self-collision termination is more promising than the wheel-mean hinge: clear stage mean 8.2 self-collision runs versus wheel_mean 16.0 (Section 4.4), although the comparison is confounded by the common +0.5 m/s terrain ceilings and the adaptive-learning-rate repair (Section 3.3).
5. [INFERENCE] More frequent disturbances did not solve composition: robust averaged 72.2 passes and 20.8 collision runs; `stack_bars` remained 0/N across checkpoints (Sections 4.4, 4.6, 14).
6. [INFERENCE] Training reward and iteration count are poor checkpoint-selection proxies; sweep pass counts are non-monotonic (Sections 4.5, 11, 14).
7. [SOURCE] Published work supports actuator torque-speed-aware RL, collision constraints, proprioceptive adaptation and game-inspired curricula (Shin et al. 2023/2025; Chane-Sane et al. 2024; Kumar et al. 2021; Long et al. 2024; Rudin et al. 2022).
8. [INFERENCE] First three changes: targeted same-side clearance shaping while retaining collision termination; a staged stack-bars curriculum; and torque-speed-aware propulsion shaping. Test each separately before combining.

## 2. Problem statement

| Problem | Report evidence | Still unknown |
|---|---|---|
| P1 Speed ceiling | All 20 evaluated checkpoints sustain 5.0–5.5 m/s; best sustained 5.53 m/s; wheel contributes 3.22–3.30 m/s and legs 1.76–2.23 m/s (Sections 7.2, 9, 15). | Whether a different gait / stride timing can raise leg contribution while retaining obstacle competence. |
| P2 Self-collision | Same-side front/rear wheel pairs dominate; best checkpoint still has 5 affected runs (Sections 4, 6.6, 15). | Whether preventive clearance shaping reduces collisions without unacceptable speed loss. |
| P3 Stacked disturbances | `stack_bars` fails for every checkpoint; `stack_uneven` has 0–1/3 passes; failures occur around x=5–6 m in logged cases (Sections 4.6, 6.4, 12.5, 15). | Which interaction causes the first unrecoverable event and whether recovery, not entry, is the main deficit. |
| P4 Wheel action / speed | Raw wheel action is frequently clipped; wheel peaks exceed 45 rad/s in 27–44/93 runs (Sections 10, 11, 13, 15). | Whether the judge threshold is 40 or 45 rad/s. |
| P5 Checkpoint selection | Training reward rises while pass counts regress or fluctuate; clear peaks at 6000/6800 rather than at the end (Sections 4.5, 11, 14). | Variance across noisy seeds and the ranking stability under a repeated suite. |
| P6 Yaw drift | Without heading hold, final heading error spans 0.7–47.9 degrees over 100 m (Sections 4.8, 12.3, 15). | Whether bias is caused by policy asymmetry, drivetrain mismatch, gait transitions or command distribution. |
| P7 Curriculum | Fleet caps rise despite at-cap error exceeding the raise bar in some runs; several terrain ceilings are not reached (Sections 11, 13, 14). | Relative contribution of noisy exam windows, promotion logic and command-distribution mismatch. |
| P8 Reward balance | Smoothness terms together are about -0.7/step; standstill penalty remains about -0.23 in robust; flight and calf speed penalties are also material (Sections 11, 13). | Which terms materially constrain high-speed actions versus merely correlate with them. |
| P9 Actuator headroom | Thigh uses about a third of speed range and 55–65% available torque at p99; knee available torque declines sharply with speed; kp×1.2 adds 0.3–0.5 m/s without retraining (Sections 7.4, 9.2). | Whether a new gait can use thigh headroom without knee saturation or increased impact loads. |
| P10 Combining changes | `all` includes changes from clear, success, robust and wheel_mean but has no completed sweep (Sections 1.3, 3.4). | Whether improvements interact constructively or interfere. |

## 3. Literature and prior-work review

### P1 – Speed, gait and wheeled-legged locomotion

| Source | What it did | What it found | Relevance | Evidence |
|---|---|---|---|---|
| Shin, Song, Ji & Park, *Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion* (arXiv 2023; IEEE Robotics & Automation Magazine 2025), [arXiv](https://arxiv.org/abs/2312.17507) | Included actuator torque-speed operating region in RL and designed a gait reward to distribute torque across legs. | [SOURCE] KAIST Hound, 45 kg, ran up to 6.5 m/s; authors report fewer infeasible motor operating points and reduced single-motor bottlenecks. | Directly relevant to the measured leg motor curve and knee torque headroom. | [SOURCE] |
| Park, Wensing & Kim, *High-Speed Bounding with the MIT Cheetah 2: Control Design and Experiments* (2017), IJRR, [DOI](https://doi.org/10.1177/0278364917694244) | Impulse-scaled feedforward force profiles, gait-pattern stabilisation and stance feedback. | [SOURCE] Demonstrated untethered 3D bounding up to 6.4 m/s. | Supports examining stance impulse, timing and gait choice rather than only raising speed reward. Different robot and actuator configuration. | [SOURCE] |
| Bjelonic et al., *Rolling in the Deep: Hybrid Locomotion for Wheeled-Legged Robots Using Online Trajectory Optimization* (2020), IEEE RA-L, [DOI](https://doi.org/10.1109/LRA.2020.2979661) | Online trajectory optimisation with wheel/base trajectory decomposition and hierarchical whole-body control. | [SOURCE] Demonstrated hybrid walking-driving gaits on a wheeled quadruped over rough terrain. | Relevant to allocating rolling and stepping across flat and rough terrain. It is not a blind PPO policy. | [SOURCE] |
| Lee, Bjelonic, Reske, Wellhausen, Miki & Hutter, *Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots* (2024), Science Robotics 9(89), [opened preprint](https://junja94.github.io/learning_robust_autonomous_navigation_and_locomotion_for_wheeled_legged_robots/assets/paper/AOW_preprint.pdf) | Model-free RL and privileged learning; hierarchical navigation/locomotion; smooth walking-driving transitions and obstacle negotiation. | [SOURCE] Reports kilometer-scale autonomous deployments in Zurich and Seville. | Closest wheeled-legged RL reference; supports terrain-dependent locomotion modes, but task includes navigation integration and privileged learning. | [SOURCE] |
| Long et al., *Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response* (2024), ICLR, [paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/3c6bd2021c10462c5164638d22f3d5d8-Paper-Conference.pdf) | Learns a proprioceptive history representation of robot response / disturbance and trains it with PPO plus contrastive optimisation. | [SOURCE] Uses joint encoders and IMU; reports agile behaviour under disturbances and compositional terrain. | Fits blind observation contract if actor input remains permitted proprioception/history. | [SOURCE] |

[INFERENCE] The wheel is already providing most of the flat propulsion. The measured remainder is produced by leg/body dynamics, so raising wheel command alone is unlikely to solve P1. A high-speed gait experiment should track thigh excursion, thigh stride frequency, knee torque utilisation, stance duration and body speed decomposition.

[SPECULATION] A stronger running/bounding component at high command could increase leg contribution. This is not established for this wheeled-quadruped; test it with speed-conditioned gait rewards and evaluate obstacle cases before retaining it.

### P2 – Self-collision prevention

| Source | What it did | What it found | Relevance | Evidence |
|---|---|---|---|---|
| Chane-Sane, Leziart, Flayols, Stasse, Souères & Mansard, *CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning* (2024), IROS, [arXiv](https://arxiv.org/abs/2403.18765) | Converts constraint violations into stochastic terminations that reduce potential future reward; designed for PPO-compatible implementation. | [SOURCE] Reports constraint adherence and real Solo quadruped obstacle traversal. | Supports treating collision as a constraint; not proof that termination alone is sufficient for this specific pair. | [SOURCE] |
| Gonzalez Diaz, *Real-Time Self-Collision Avoidance for Dynamic Legged Robots* (2023), MIT Master's thesis, [MIT record](https://hdl.handle.net/1721.1/150122) | Control barrier functions with whole-body control; avoids self-collision when footstep/swing trajectories are infeasible. | [SOURCE] Simulation and hardware experiments report avoidance of swing-leg collisions. | Geometric basis for preventive clearance. Its model-based controller is not the project's PPO policy. | [SOURCE] |
| Bjelonic et al. (2020), *Rolling in the Deep*, [DOI](https://doi.org/10.1109/LRA.2020.2979661) | Optimises hybrid wheel/leg motion. | [SOURCE] Shows varied hybrid gaits on rough terrain. | Supports terrain-conditioned leg/wheel coordination; no directly reported zero-self-contact RL metric. | [SOURCE] |

[INFERENCE] Retain clear-stage termination but supplement it with a preventive, pair-specific clearance term. Section 6.6 identifies same-side front/rear wheel pairs (FL–RL or FR–RR) in almost every stage/checkpoint, making this a better first target than a generic all-pair penalty.

[SPECULATION] A smooth barrier-like reward on the distance between the relevant wheel/leg assemblies will reduce collision before contact. Measure minimum pair clearance and contact duration; do not assume a reward alone guarantees zero contact.

### P3 – Payload, blind adaptation, latency and disturbance composition

| Source | What it did | What it found | Relevance | Evidence |
|---|---|---|---|---|
| Kumar, Fu, Pathak & Malik, *RMA: Rapid Motor Adaptation for Legged Robots* (2021), RSS XVII, [proceedings](https://roboticsproceedings.org/rss17/p011.html) | Base policy plus adaptation module using recent proprioceptive experience to adapt to payload, terrain and wear. | [SOURCE] Simulation-trained adaptation deployed on A1 without fine-tuning; paper reports adaptation in fractions of a second. | Supports using history to infer hidden load/friction changes. | [SOURCE] |
| Long et al. (2024), *Hybrid Internal Model*, ICLR, [paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/3c6bd2021c10462c5164638d22f3d5d8-Paper-Conference.pdf) | Estimates disturbances from robot response and historical proprioception, using contrastive learning. | [SOURCE] Reports robustness to noise and compositional / difficult terrain. | Particularly good fit for blind actor restrictions; privileged information need not be deployed. | [SOURCE] |
| Imai, Zhang, Zhang, Kierebinski, Yang, Qin & Wang, *Vision-Guided Quadrupedal Locomotion in the Wild with Multi-Modal Delay Randomization* (2021 preprint), [arXiv](https://arxiv.org/abs/2109.14549) | Randomises the timing of buffered observation streams to model latency/asynchrony. | [SOURCE] Reports improved real-world deployment under delayed inputs and obstacle-rich terrain. | Use the proprioceptive delay principle only; vision is outside this project's actor contract. | [SOURCE] |

[INFERENCE] Robust-stage disturbance frequency was increased, yet stack-bad outcomes remained. The local one-factor-out table (Section 12.5) shows that individual removals do not consistently rescue the run. The failure is therefore not demonstrated to be a single-factor payload or push issue.

[SPECULATION] The decisive failure may be a loss of recoverability after first obstacle contact, compounded by shifted COM and delayed response. Add event-aligned logging from first contact through fall: base roll/pitch, wheel and foot contacts, GRF, actuator torque, command error, latency state and pairwise clearances.

### P4 – Saturation and bounded actions

| Source | What it did | What it found | Relevance | Evidence |
|---|---|---|---|---|
| Schulman et al., *Proximal Policy Optimization Algorithms* (2017), arXiv, [paper](https://arxiv.org/abs/1707.06347) | Introduces PPO clipped surrogate objective. | [SOURCE] PPO clipping constrains policy update objective; it is not a physical action saturation guarantee. | Clarifies why PPO's clip parameter does not solve wheel command clipping. | [SOURCE] |
| RSL-RL, PPO configuration, [documentation](https://leggedrobotics.github.io/rsl_rl/guide/configuration.html) | Documents PPO schedule, KL adaptation, epochs, minibatches, entropy and clipping configuration. | [SOURCE] Adaptive learning rate can use observed KL. | Direct stack reference. | [SOURCE] |
| Shin et al. (2023/2025), actuator-constrained RL, [arXiv](https://arxiv.org/abs/2312.17507) | Constrains motor operating regions during learning. | [SOURCE] Reports high-speed gait and reduced infeasible motor states. | Better physical analogy than a generic wheel-mean regulariser. | [SOURCE] |

[INFERENCE] The wheel-mean penalty regularises the Gaussian mean, not the actual sampled action after stochastic exploration. It may reduce the mean while still allowing tail samples and physical back-driving to exceed the executable range. The report's wheel_mean stage also traded away obstacle and 30 ms latency performance (Sections 4.4, 4.6, 13, 14).

[SPECULATION] A squashed Gaussian for the wheel dimensions could prevent repeatedly sampling values outside the executable range. It must use the correct change-of-variables log probability in PPO; simply applying tanh after sampling while retaining the unsquashed Gaussian log probability is incorrect. Keep the deployed wheel target clip at ±45 rad/s and raw action clip unchanged. A distribution/architecture change may require training from scratch.

### P5 – Evaluation and checkpoint selection

| Source | What it did | What it found | Relevance | Evidence |
|---|---|---|---|---|
| Rudin, Hoeller, Reist & Hutter, *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning* (2022), CoRL / PMLR 164, [paper](https://proceedings.mlr.press/v164/rudin22a.html) | Analysed large-scale parallel RL and a game-inspired terrain curriculum. | [SOURCE] Demonstrated rapid policy generation and transfer on ANYmal; provides a parallel curriculum method. | Supports large-scale training but not the project's exact checkpoint selector. | [SOURCE] |
| MuJoCo Warp documentation, [docs](https://mujoco.readthedocs.io/en/latest/mjwarp/) | Describes throughput-oriented GPU simulation and CPU/GPU characteristics. | [SOURCE] Notes GPU simulation may show nondeterministic numerical differences. | Supports keeping deterministic CPU evaluation separate from training metrics. | [SOURCE] |

[INFERENCE] Use the fixed scenario suite as the principal model-selection metric. Keep training reward, curriculum levels and falls as diagnostics, not as substitutes. For noisy cases, run multiple seeds; for deterministic cases, repeated identical seeds add little information according to Section 1.3.

### P6 – Yaw drift and heading

Lee et al. (2024) support integrated locomotion/navigation, and RMA/HIM support history-based proprioceptive adaptation. I did not find a source directly establishing a solution for long-range yaw bias in this exact blind wheeled-quadruped configuration.

[INFERENCE] The evaluator's heading hold hides a deployment-relevant failure. Add a no-heading-hold straight-line test with zero yaw command and report mean yaw rate, final heading error, lateral displacement and speed. Include both directions and multiple speed commands.

[SPECULATION] A small speed-conditioned yaw-rate bias term or symmetry regularisation could reduce drift. It must be tested in both travel directions to avoid learning a one-sided correction. Do not add a heading controller to the deployed policy unless the competition contract permits it.

### P7 – Curriculum design

Rudin et al. (2022) introduce a game-inspired curriculum for thousands of parallel robots. Their paper describes terrain progression as a direct measure of policy performance, avoiding a separate generator network.

[INFERENCE] The project's fleet cap and per-terrain caps should be independently promoted only when the corresponding command tracking and collision-free completion criteria are satisfied. Do not let flat-ground speed exams imply obstacle competence.

[SPECULATION] Use a separate stacked-terrain curriculum, promoting combinations only after individual components are mastered. Maintain a minimum sampling floor for already-mastered terrain so that the policy does not forget it.

### P8 – Reward balance

The reviewed sources support physical constraints, gait timing, motor operating regions and energy-aware locomotion, but I found no source establishing optimal weights for this exact `action_rate`, `smoothness`, `joint_torque_rate`, flight and axis-specific standstill combination.

[INFERENCE] The sum of reward magnitudes is not the same as the actor-gradient contribution. Log per-term reward, per-term gradient norm (or an offline finite-difference sensitivity proxy), and correlation with speed/terrain failure before changing weights.

[INFERENCE] The per-axis standstill term is conceptually preferable to penalising all motion whenever the whole twist is zero, but Section 13 notes that its implementation also charges sway/yaw during forward motion when those axes are commanded zero.

[SPECULATION] Make smoothness weights command-speed dependent: retain stronger damping at standstill/low speed and relax only the components that suppress high-speed propulsion. Run one-term-at-a-time ablations.

### P9 – Actuator headroom

Shin et al. (2023/2025) are the most directly relevant source: they explicitly train within motor torque-speed operating regions and balance torque across legs.

[INFERENCE] The measured knee torque-speed curve is more informative than a single no-load-speed threshold. A speed-conditioned torque envelope penalty should use the dyno curve already used during training and avoid changing deployment actuator parameters.

[SPECULATION] Thigh speed headroom may support increased leg propulsion, but only if the new gait does not transfer excessive demand to the knee or increase impact loads. Measure p95/p99 torque utilisation, thigh/calf speed, positive mechanical power and GRF.

### P10 – Combining changes

CaT demonstrates a PPO-compatible constraint approach; Rudin et al. demonstrate parallel curriculum design; HIM/RMA demonstrate history-based adaptation. None establishes that this exact set of changes will combine additively.

[INFERENCE] The current stage comparisons are confounded: the baseline has a frozen learning-rate schedule, the four stage runs have adaptive LR, and clear/success/robust also include the +0.5 m/s per-terrain ceilings (Sections 3.2–3.3). Do not attribute all between-stage differences to the nominal stage change.

[SPECULATION] Clearance shaping and a staged stack curriculum may be complementary. Wheel action bounding and high-speed propulsion rewards may interfere. Test combined changes only after isolated runs.

## 4. Candidate solutions, ranked

### Rank 1 – Pair-specific preventive clearance shaping

**Mechanism [INFERENCE]:** Keep clear-stage self-collision termination and add a smooth penalty on the minimum clearance between same-side front/rear wheel-leg assemblies. Section 6.6 identifies FL–RL / FR–RR as the recurring pair. Use a soft barrier that activates before contact, not only after a force sensor fires.

A candidate reward is \(r_c=-w_c[\max(0,d_{\mathrm{safe}}-d)]^2\). This is a proposed form, not a formula reported by the cited work.

**Source:** Gonzalez Diaz (2023), MIT thesis, CBF-based self-collision avoidance; Chane-Sane et al. (2024), CaT.

**mjlab implementation:** Add a reward term in the task reward configuration using geom/link positions or an appropriate sensor. Keep `self_collision` termination enabled. Log each pair's minimum distance and contact count.

**Contract:** Compatible; no changes to robot model, action interface, PD gains or observation layout.

**Success criteria:** Fewer than the clear-stage best of 5 self-collision runs/93; retain at least 85/93 passes; improve blocks/mixed/step families; flat dash remains near the clear reference (19.36 s in Section 4.1).

**Risks:** Over-large clearance margin can constrain stance width or stride and reduce obstacle negotiation.

**Cheap first experiment:** Add clearance logging to existing evaluation trajectories and replay a small set of collision cases against candidate reward curves before a full run.

### Rank 2 – Staged stacked-obstacle curriculum

**Mechanism [INFERENCE]:** Progress from bars alone to bars plus one disturbance, then combinations, and finally the full payload/COM/push/friction/latency/noise stack.

**Source:** Rudin et al. (2022), game-inspired curriculum; RMA/HIM support adaptation to disturbances.

**mjlab implementation:** Add a curriculum manager that samples combination levels with separate counters and minimum sampling floors. Promote on collision-free completion and tracking criteria, not only episode survival. Preserve the current base terrain distribution.

**Contract:** Compatible.

**Success criteria:** At least 2/3 `stack_bars` passes in the first full evaluation; improve `stack_uneven`; no increase in self-collision runs; preserve clear-stage hard-group performance.

**Risks:** Over-sampling hard combinations may erode basic terrain performance. Do not infer that more disturbances automatically means more robustness (robust-stage results, Sections 4.4 and 4.6).

**Cheap first experiment:** Run a short sampling audit; verify the actual joint distribution of payload, COM, push, friction, latency, noise and obstacle type across 4096 environments.

### Rank 3 – Torque-speed-aware propulsion shaping

**Mechanism [INFERENCE]:** Penalise sustained proximity to the measured actuator torque-speed boundary, with a torque-sharing objective across the four legs. Avoid a simple no-load-speed threshold as the only signal.

**Source:** Shin et al. (2023 preprint / 2025 IEEE RAM article).

**mjlab implementation:** Add a reward/constraint term computed from the existing dyno curve and current joint speed/torque. Use per-leg and per-joint normalised utilisation. Keep actuator dynamics and limits unchanged.

**Contract:** Compatible if the measured curve is used only as a training objective and no actuator parameter or model is changed in deployment.

**Success criteria:** Improve sustained flat speed beyond the report's 5.53 m/s reference; keep p99 torque utilisation within the measured envelope; reduce knee-speed runs; retain obstacle pass rate. Report thigh/calf p95 speed, stride frequency and positive mechanical power.

**Risks:** Penalising too strongly can suppress propulsion. Training uses measured leg curves while the scenario sweep uses a DC model (Section 1.3); compare like with like and add a measured-curve evaluation.

**Cheap first experiment:** Offline sweep of candidate envelope penalties on saved trajectories, plotting predicted torque margin versus measured speed.

### Rank 4 – Bounded wheel action distribution

**Mechanism [INFERENCE]:** Replace the unbounded Gaussian wheel dimensions with a mathematically correct bounded/squashed distribution so probability mass is not wasted on values that the executable clip maps to the same target.

**Source:** PPO (Schulman et al. 2017) and RSL-RL PPO implementation/configuration. The cited sources do not establish this particular wheel-specific design.

**mjlab/rsl-rl implementation:** Modify actor distribution and PPO log-probability calculation with correct transformed density. Preserve four wheel outputs, action scaling and ±9 wheel-action executable range. Track raw actions, means, standard deviations, fraction at clip and physical wheel speed.

**Contract:** Potentially compatible: same observation layout, action order, scales and clip. It changes the policy distribution/architecture; train from scratch if required by the implementation.

**Success criteria:** Lower raw-action saturation and wheel peaks >45 rad/s while preserving `latency_30ms`, E/H passes and clear-stage collision count.

**Risks:** Wheel compensation on obstacles may be clipped too early; a wheel bound may transfer load to knees.

**Cheap first experiment:** Compare old and candidate distribution samples, log probabilities and gradients offline before training.

### Rank 5 – History-based blind adaptation

**Mechanism [INFERENCE]:** Learn a latent representation of payload/friction/latency effects from the existing proprioceptive history.

**Sources:** RMA (Kumar et al. 2021) and HIM (Long et al. 2024).

**mjlab implementation:** Add an auxiliary history encoder and contrastive/future-response loss. Privileged payload/friction labels may supervise critic/auxiliary training but must not be fed to the exported actor. Export actor with only allowed observations.

**Contract:** Compatible if the actor consumes only allowed proprioception, commands, last action and permitted history. Architecture change means training from scratch.

**Success criteria:** Improve `m10_corner`, `latency_30ms`, `stack_bars`, `stack_uneven` without losing flat speed or ordinary terrain passes.

**Risks:** Extra representation loss may not translate into better control; adaptation may be too slow for the first obstacle.

**Cheap first experiment:** Train a small auxiliary predictor on logged histories to see whether disturbance class/response is recoverable before adding it to PPO.

### Rank 6 – Decouple fleet and terrain curriculum promotion

**Mechanism [INFERENCE]:** Require fleet cap tracking competence before raising fleet cap; require collision-free terrain competence before raising each terrain cap.

**Source:** Rudin et al. (2022) automatic curriculum.

**Implementation:** Separate promotion counters and held-out exam batches for flat speed and each terrain. Use collision-free completion, tracking error and confidence bounds. Keep a sampling floor for each terrain.

**Contract:** Compatible.

**Success criteria:** At-cap absolute error falls below the report's raise bar; terrain caps increase only where their own exam criteria pass; no degradation in the fixed sweep.

**Risks:** Conservative promotion may delay exposure to high commands. Make sure exam command distribution covers the upper cap.

### Rank 7 – Speed-conditioned smoothness and flight penalties

**Mechanism [INFERENCE]:** Make action-rate and torque-rate weights depend on commanded speed; do not relax all smoothness terms globally.

**Source:** Park et al. (2017) supports dynamic stance impulse and gait timing, but not these exact RL reward weights.

**Implementation:** Speed-conditioned reward functions in mjlab. Keep strong low-speed/standstill damping; selectively reduce high-speed action-rate suppression.

**Contract:** Compatible.

**Success criteria:** Improve sustained flat speed and stride metrics without increasing falls, self-collisions, wheel peaks or GRF extremes.

**Risks:** Oscillation, impact loads and unstable action changes.

### Rank 8 – Explicit no-heading-hold training/evaluation

**Mechanism [INFERENCE]:** Add a zero-yaw command and no-heading-hold evaluation to checkpoint selection. Consider symmetry regularisation only after diagnosing the cause.

**Sources:** No directly matching paper found for this exact blind wheeled-quadruped yaw-bias problem; RMA/HIM are adjacent proprioceptive adaptation references.

**Implementation:** Evaluation script change first; if needed, add zero-yaw tracking reward and mirrored-command consistency loss.

**Contract:** Compatible.

**Success criteria:** Reduce final heading error and lateral displacement over the report's 100 m test while preserving speed and turning capability.

**Risks:** A fixed bias correction can overfit one direction or speed.

## 5. How the four stages fit together

| Stage | Keep | Drop / reconsider | Reason |
|---|---|---|---|
| wheel_mean | Action saturation logging; evidence that knee-speed runs can fall. | Strong mean hinge as primary objective. | Stage mean 74.0 passes, 16.0 collision runs; worse than baseline/clear (Section 4.4). |
| clear | Self-collision termination; `clear_6800` and `clear_6000` as candidate checkpoints. | Generic clearance penalty as sole geometric mechanism. | Clear stage mean 83.5 passes and 8.2 collision runs; best balance (Section 4.4). |
| success | Collision-aware curriculum exam logic as an assessment signal. | Treating exam-only changes as direct policy improvements. | Exam changes do not directly change actor reward/termination (Section 13); stage mean 77.0 passes, 16.0 collision runs (Section 4.4). |
| robust | Disturbance logging; per-axis standstill concept for further audit. | Increasing disturbance frequency globally without staged mastery. | Lowest stage mean passes (72.2) and highest collision count (20.8), despite fewer falls (Section 4.4). |

### Contradictions and resolution

1. **Training reward vs sweep:** clear has strong sweep results despite poor training terrain fall fractions; success has low blocks training falls but poor blocks sweep pass rate (Section 14 item 1). [INFERENCE] Trust the fixed sweep for selection because it directly measures the target cases. Add repeated noisy seeds and keep training metrics diagnostic.
2. **Speed vs robustness:** success_4800 is fastest (18.86 s dash, 5.47 m/s) but has 72 passes and 12 falls; clear_6800 has 85 passes (Sections 4.1, 14 item 2). [INFERENCE] Use constrained selection: maximise speed only among checkpoints meeting minimum safety/pass criteria.
3. **Termination vs collision-aware exams:** clear changes policy experience; success changes curriculum evaluation, not direct actor loss (Section 13 items 3–4). [INFERENCE] Retain termination as the policy constraint and collision-aware exams as promotion logic.
4. **Wheel mean vs clear:** wheel_mean reduces knee-speed runs but raises collision counts and harms some terrain/latency cases (Sections 4.4, 13, 14 item 4). [INFERENCE] Do not combine its existing penalty unmodified with clear; test bounded distribution separately.
5. **Robust disturbance frequency vs stacked cases:** robust trains disturbances more often but `stack_bars` remains unsuccessful (Sections 4.6, 14 item 8). [INFERENCE] Composition requires its own staged curriculum, not merely more independent disturbance samples.
6. **Training length vs quality:** rewards rise but pass counts fluctuate (Section 14 item 7). [INFERENCE] Use periodic sweep-based checkpoint selection and early stopping on held-out metrics.
7. **Ceiling confound:** clear/success/robust have +0.5 m/s terrain ceilings, wheel_mean does not; no ceiling-only run exists (Section 3.3). [INFERENCE] A ceiling-only ablation is needed before attributing stage differences to the nominal change.

### How to combine stages

[INFERENCE] Start from `clear model_6800`, not robust or wheel_mean. Keep collision termination, add only one new mechanism at a time, and preserve the current PPO/4096-env/MoE stack initially. Introduce curriculum changes only after the corresponding skill is demonstrated. Run the combined stage only after each component passes its own acceptance test. The existing `all` stage has no completed evaluation and should not be treated as evidence.

## 6. Proposed experiment queue

**Checkpoint:** resume from `clear model_6800`. It has 85/93 passes and 5 collision runs (Section 4.1), the best balanced result in the reported selection table. Also preserve `clear model_6000` (87/93 passes, 6 collision runs) as a control/reference. Before training, evaluate both on the exact same extended suite.

| Stage | 2500-iteration change | Why this order | Keep/drop decision |
|---|---|---|---|
| 0 – Evaluation/logging (no training budget) | Add all-candidate stance duration/duty factor; same-side wheel pair distance over time; measured-curve torque-speed sweep; no-heading-hold 100 m test; event-aligned stack logs. | Resolve missing observables before interpreting the next training run. | Required diagnostics complete and repeatable. |
| 1 – Clearance | Add pair-specific preventive clearance shaping; retain self-collision termination. | Directly targets recurring geometric failure with clear as base. | Keep if collision runs fall below 5/93, passes stay ≥85/93, and dash remains near 19.36 s. |
| 2 – Stack curriculum | Staged `stack_bars`/`stack_uneven` combinations, with minimum sampling floors. | Address the universal hard-case failure after the collision geometry is better controlled. | Keep if stack_bars reaches ≥2/3 and no meaningful regression in the main suite. |
| 3 – Motor envelope | Add measured torque-speed utilisation shaping and leg torque-sharing objective. | Improve leg propulsion while protecting knee headroom. | Keep if sustained speed exceeds 5.53 m/s or p99 utilisation improves without losing passes. |
| 4 – Wheel distribution | Replace wheel Gaussian with a correctly transformed bounded distribution; same output/action contract. | Test wheel saturation without the earlier mean-only penalty. | Keep if saturation and >45 rad/s cases fall and latency/terrain success remains. |
| 5 – Combined | Combine only the individually retained changes (clearance + stack curriculum + motor envelope + bounded wheel policy if it passed). | Measure interactions after isolated attribution. | Compare against clear_6800 and clear_6000 on identical suites; retain only if Pareto-dominant or improves the agreed competition score. |

**Evaluation and logging to add first**

- [INFERENCE] Repeat noisy/randomised cases with multiple seeds; retain single deterministic runs where repeated seeds are identical (Section 1.3).
- [INFERENCE] Run the measured leg motor curve in evaluation, or at least add a paired evaluator sweep using it; current sweep uses DC model while training/judge use measured curve (Section 1.3).
- [INFERENCE] Add stance duration and duty factor for all candidate checkpoints, including robust candidates; current stance logs cover only six flat-dash re-runs and robust checkpoints are unavailable locally (Section 1.3).
- [INFERENCE] Add exact same-side pair distances and contact onset to the time series; per-pair collision summaries already exist in `metrics.json` (Section 6.6).
- [INFERENCE] Add no-heading-hold 100 m runs at several speeds and both directions (Section 12.3).
- [INFERENCE] For stack cases, log first contact, first self-contact, first body contact, base attitude, COM response, wheel speeds, actuator torque, latency and command tracking in a common time base (Section 12.5).
- [INFERENCE] Keep CPU MuJoCo sweep deterministic for selection and record the exact evaluator config/hash; do not compare the earlier 114-case sweep with the later 93-case sweep as if identical (Section 1.3).

## 7. Points for discussion

1. **Wheel-speed failure threshold:** Is the judge threshold 40 or 45 rad/s? The report explicitly says this is unknown (Sections 2, 15). Until confirmed, report both thresholds; do not change the frozen clip.
2. **Payload cap:** Team notes say 10 kg, but an earlier reading of the problem statement suggested 10–25 kg (Section 2). Confirm official rule and retain a separate robustness diagnostic if payload above 10 kg is not scored.
3. **Speed vs terrain robustness:** Hardware dash is reportedly 60% of score and hidden simulation 25% (Section 2). What minimum pass/collision threshold is non-negotiable before selecting a faster checkpoint? Recommendation: define this before training and use a constrained Pareto selector.
4. **Self-collision rule:** Does any contact count, or only a specified sensor/force threshold? Training termination uses >1 N (Section 3.4). Confirm the judge's exact collision detector.
5. **Stacked obstacle composition:** Which disturbance combinations are actually present in the judge? The local full stack includes payload/COM, three pushes, friction randomisation, 20 ms latency, noise and encoder bias (Section 12.5). Confirm whether all occur simultaneously in the scored exam.
6. **Heading controller:** The report says the judge reportedly has no heading controller (Section 2). Confirm whether command yaw is zero and whether the judge measures lateral drift/heading. Selection should include the no-heading-hold test regardless.
7. **Architecture budget:** Is training from scratch acceptable? A bounded distribution or new history encoder may require it. If time is limited, prioritise reward/curriculum changes that resume from clear_6800.

## 8. Reasoning notes and assumptions

1. [INFERENCE] **Why clear_6800 is the starting point:** Section 4.1 reports 85 passes, 5 collision runs and 6 falls. Clear_6000 has 87 passes but 6 collisions and 4 falls. The choice is a judgement about balancing pass count and collision count, not a claim that clear_6800 dominates every metric. Keep both.
2. [INFERENCE] **Why not start from success_4800:** It is fastest in the reported flat dash, but has 72 passes and 12 falls (Sections 4.1, 14). If the judge treats any fall as failure, this is a poor default.
3. [INFERENCE] **Why not start from robust:** Robust has fewer falls on average but lower pass rate and more collisions (Section 4.4). Lower fall count alone is not equivalent to robustness when collision itself fails a case.
4. [INFERENCE] **Why not retain wheel_mean:** It reduces knee-speed runs but the sweep shows substantial collision and terrain regression (Sections 4.4, 4.6, 13). The causal mechanism is not established because the stage also differs in curriculum and adaptive-LR context.
5. [INFERENCE] **Why staged disturbances:** The local ablation table does not show one simple factor whose removal consistently rescues the stacked-bars trial (Section 12.5). Curriculum should teach components and then combinations; this is a testable design choice, not a demonstrated result.
6. [INFERENCE] **Why torque-speed rather than speed-only penalties:** A motor's feasible torque depends on speed. The measured curve and Shin et al. support considering the operating region; a single no-load speed cutoff loses this relationship.
7. [INFERENCE] **Why a no-heading-hold test:** The reported sweep's heading hold makes mean yaw rate appear near zero even when free-running tests show bias (Section 12.3). The judge reportedly has no heading controller (Section 2).
8. [INFERENCE] **Why use full-sweep checkpoint selection:** Results are non-monotonic and reward is not predictive (Section 14). The suite is imperfect (one run per case; DC motor evaluator), so improve the suite rather than reverting to training reward.
9. [INFERENCE] **Why separate the common ceiling effect:** Clear, success and robust all receive +0.5 m/s terrain ceilings, but no isolated ceiling-only run exists (Section 3.3). It is not valid to attribute their differences entirely to their named intervention.
10. [INFERENCE] **Why defer `all`:** It combines several interventions and has no completed sweep (Section 1.3). A result from it would not isolate cause; it is useful only after single-factor results exist.

## 9. References

All URLs below were opened during this research. “Full” means the full paper/page was opened and inspected; “abstract/record” means only the abstract, metadata or repository record was accessible.

1. **Young-Ha Shin, Tae-Gyu Song, Gwanghyeon Ji & Hae-Won Park.** “Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion.” arXiv preprint, 2023; subsequently published as “Reinforcement Learning for High-Speed Quadrupedal Locomotion With Motor Operating Region Constraints: Mitigating Motor Model Discrepancies through Torque Clipping in Realistic Motor Operating Region,” *IEEE Robotics & Automation Magazine*, 32(2), 2025, pp. 49–59. https://arxiv.org/abs/2312.17507 and https://doi.org/10.1109/MRA.2024.3487322. **Read:** arXiv paper opened; publication metadata/abstract also checked.
2. **Elliot Chane-Sane, Pierre-Alexandre Leziart, Thomas Flayols, Olivier Stasse, Philippe Souères & Nicolas Mansard.** “CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning.” *2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. https://arxiv.org/abs/2403.18765. **Read:** full arXiv text opened; IEEE Xplore abstract fetch failed.
3. **Hae-Won Park, Patrick M. Wensing & Sangbae Kim.** “High-Speed Bounding with the MIT Cheetah 2: Control Design and Experiments.” *The International Journal of Robotics Research*, 36(2), 2017, pp. 167–192. https://doi.org/10.1177/0278364917694244. **Read:** full publisher page and abstract; paper page opened.
4. **Marko Bjelonic, Prajish Sekoor Lakshmana Sankar, Carmine Dario Bellicoso, Heike Vallery & Marco Hutter.** “Rolling in the Deep: Hybrid Locomotion for Wheeled-Legged Robots Using Online Trajectory Optimization.” *IEEE Robotics and Automation Letters*, 5(2), 2020, pp. 3626–3633. https://doi.org/10.1109/LRA.2020.2979661. **Read:** publisher/research portal record and abstract; not full article.
5. **Joonho Lee, Marko Bjelonic, Alexander Reske, Lorenz Wellhausen, Takahiro Miki & Marco Hutter.** “Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots.” *Science Robotics*, 9(89), 2024, eadi9641. https://doi.org/10.1126/scirobotics.adi9641; opened author preprint https://junja94.github.io/learning_robust_autonomous_navigation_and_locomotion_for_wheeled_legged_robots/assets/paper/AOW_preprint.pdf. **Read:** full preprint opened.
6. **Ashish Kumar, Zipeng Fu, Deepak Pathak & Jitendra Malik.** “RMA: Rapid Motor Adaptation for Legged Robots.” *Robotics: Science and Systems XVII*, 2021. https://roboticsproceedings.org/rss17/p011.html. **Read:** proceedings page and abstract; not full paper.
7. **Junfeng Long, Ziru Wang, Quanyi Li, Jiawei Gao, Liu Cao & Jiangmiao Pang.** “Hybrid Internal Model: Learning Agile Legged Locomotion with Simulated Robot Response.” *International Conference on Learning Representations (ICLR)*, 2024. https://proceedings.iclr.cc/paper_files/paper/2024/file/3c6bd2021c10462c5164638d22f3d5d8-Paper-Conference.pdf. **Read:** full PDF opened.
8. **Daniel Gonzalez Diaz.** “Real-Time Self-Collision Avoidance for Dynamic Legged Robots.” Master's thesis, Massachusetts Institute of Technology, 2023. https://hdl.handle.net/1721.1/150122. **Read:** MIT repository record and abstract; thesis PDF not inspected.
9. **Chieko Sarah Imai, Minghao Zhang, Yuchen Zhang, Marcin Kierebinski, Ruihan Yang, Yuzhe Qin & Xiaolong Wang.** “Vision-Guided Quadrupedal Locomotion in the Wild with Multi-Modal Delay Randomization.” arXiv preprint, 2021. https://arxiv.org/abs/2109.14549. **Read:** full arXiv text opened.
10. **Nikita Rudin, David Hoeller, Philipp Reist & Marco Hutter.** “Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.” *Proceedings of the 5th Conference on Robot Learning*, PMLR 164, 2022, pp. 91–100. https://proceedings.mlr.press/v164/rudin22a.html. **Read:** full proceedings page and paper PDF opened.
11. **John Schulman et al.** “Proximal Policy Optimization Algorithms.” arXiv preprint, 2017. https://arxiv.org/abs/1707.06347. **Read:** citation/abstract-level reference; not used for claims beyond PPO's clipped objective.
12. **RSL-RL maintainers / ETH Zurich and NVIDIA.** “RSL-RL Configuration Guide.” Official documentation, continuously maintained. https://leggedrobotics.github.io/rsl_rl/guide/configuration.html. **Read:** documentation page opened.
13. **Google DeepMind / NVIDIA MuJoCo team.** “MuJoCo Warp (MJWarp).” Official MuJoCo documentation, continuously maintained. https://mujoco.readthedocs.io/en/latest/mjwarp/. **Read:** documentation page opened.
14. **mujocolab contributors.** “mjlab: Isaac Lab API, powered by MuJoCo-Warp, for RL and robotics research.” Open-source repository, continuously maintained. https://github.com/mujocolab/mjlab. **Read:** repository page opened; used only to confirm stack compatibility and project description.

## 10. Appendix – all inference and speculation claims with tests

| Claim | Type | Derived from | Test to confirm/refute |
|---|---|---|---|
| Speed ceiling is not wheel-speed-only; leg propulsion is the best near-term speed lever. | [INFERENCE] | Sections 7.2, 12.4, 15. | Speed ladder with decomposition, thigh/calf p95, stance/duty factor and torque utilisation. |
| Clear_6800 is best balanced starting point; clear_6000 is alternative. | [INFERENCE] | Section 4.1. | Same extended sweep, same seeds/config for both checkpoints. |
| Pair-specific clearance shaping can reduce recurring same-side collisions. | [SPECULATION] | Section 6.6 plus MIT CBF thesis. | Add pair distance logging and isolated clearance reward run. |
| Self-collision termination should remain, but needs preventive shaping. | [INFERENCE] | Sections 4, 6, 13. | Compare termination-only vs termination+clearance on identical seed suite. |
| Stacked failures are compositional / recovery-related, not demonstrably one-factor. | [INFERENCE] | Section 12.5 one-factor-out table. | Event-aligned first-contact/fall logs and staged factorial disturbance tests. |
| A staged stack curriculum will improve stack_bars. | [SPECULATION] | Section 4.6 and Rudin curriculum. | Promote through individual and combined disturbances; track stack pass rate and retention. |
| Torque-speed-aware reward is more informative than no-load speed alone. | [INFERENCE] | Section 7.4 and Shin et al. | Offline penalty sweep; evaluate torque margin and pass rate. |
| More leg propulsion may be obtained by using thigh headroom. | [SPECULATION] | Section 7.4 and 7.5. | Gait reward ablation with thigh speed/ROM, knee torque p99, GRF and speed. |
| Mean-only wheel penalty does not guarantee sampled action bounds. | [INFERENCE] | Stage definition Section 3.4 and Section 13. | Log raw action samples, Gaussian tails, executed actions and clipping. |
| Squashed/bounded wheel policy may reduce clipping without losing obstacle compensation. | [SPECULATION] | PPO/RSL-RL references and wheel_mean results. | Offline distribution/log-probability test, then isolated training and terrain/latency sweep. |
| History adaptation can infer payload/friction/latency response within allowed actor inputs. | [INFERENCE] | RMA/HIM plus Sections 2 and 3.1. | Auxiliary prediction/contrastive probe on logged histories; actor ablation. |
| Fleet and per-terrain curricula should promote independently with collision-free success. | [INFERENCE] | Sections 11, 13, 14; Rudin et al. | Compare current exam vs collision-aware tracking exam; log promotion decisions. |
| Speed-conditioned smoothness can improve speed while preserving stability. | [SPECULATION] | Section 11 reward magnitudes and Park et al. gait timing. | One-term-at-a-time speed-conditioned ablation; track falls, contacts, action rates and dash. |
| No-heading-hold evaluation is necessary because heading hold masks bias. | [INFERENCE] | Sections 2, 12.3. | 100 m zero-yaw runs at several speeds, both directions, no heading controller. |
| Speed-conditioned yaw bias correction could reduce drift. | [SPECULATION] | Section 12.3. | Train/evaluate both directions and speeds; check turning performance. |
| Sweep-based selection is superior to training reward/iteration. | [INFERENCE] | Sections 4.5, 11, 14. | Correlate checkpoint reward with repeated held-out suite; use sweep Pareto selector. |
| Current stage comparisons are confounded by LR repair and terrain ceiling change. | [INFERENCE] | Sections 3.2–3.3. | Run isolated ceiling-only and, if feasible, matched-LR control. |
| Clearance shaping and stack curriculum may complement each other; wheel bounding and speed reward may interfere. | [SPECULATION] | Individual stage outcomes and mechanism. | Factorial combined run only after individual acceptance; compare to single-factor baselines. |

## Sources not found / limits

- No directly matching published study was found that establishes a solution to long-range yaw drift in this exact blind wheeled-quadruped setup.
- No opened source established the optimal numerical weights for this project's combined smoothness, flight and per-axis standstill penalties.
- The IEEE Xplore CaT page returned a fetch error; the arXiv full text was opened and used instead.
- The MIT self-collision thesis repository record was opened, but the thesis PDF itself was not inspected.
- The Max wheeled-legged robot paper was found in IEEE search results, but its page could not be opened; it is therefore not used as an evidentiary claim.
- No source was found that establishes the judge's wheel-speed threshold, payload rule, or hidden-simulation exact contact semantics. These require official competition clarification.
- The cited wheel-legged papers are not all blind PPO policies; their methods are used as mechanism-level references, not as direct performance predictions for DHAV-1W.

