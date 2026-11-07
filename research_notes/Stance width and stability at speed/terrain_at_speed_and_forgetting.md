# Terrain robustness at speed, forgetting during speed fine-tunes, and drop landing (RL legged / wheeled-legged)

Scope note: written for DHAV-1W (12 PD leg joints + 4 wheels, r_wheel 0.086 m, stand height ~0.44 m, blind PPO policy with estimator, MuJoCo Warp training, CPU-MuJoCo obstacle course). "Inference" bullets are my own reasoning, not claims from the sources.

## Q1. Which papers report both high speed (>2.5 m/s) and stairs/rough terrain with one policy, and what curriculum did they use?

### Takeaway
Very few papers show one policy above 2.5 m/s on stairs. The clearest case is LP-ACRL (ETH, 2026): ANYmal D at 3.0 m/s on flat and 2.5 m/s on stairs, slopes and gravel. It uses height scans plus a learning-progress curriculum over a joint grid of velocity x terrain type x difficulty. The wheeled-legged ANYmal of Lee et al. (Sci. Robotics 2024) peaks at 5.0 m/s on flat, but its rough-terrain tests used commands of 2 m/s or less. Fast blind policies (Mini Cheetah, 3.9 m/s) were trained on flat ground only, and their authors name the flat-speed vs rough-robustness trade-off directly.

### Cited Findings
**LP-ACRL: "Scaling Rough Terrain Locomotion with Automatic Curriculum RL" (ETH, arXiv 2601.17428)**
- ANYmal D (12 DoF, joint-position actions). On the real robot it reached 3.0 m/s on flat and 2.5 m/s on stairs, slopes and gravel, plus up to 3.0 rad/s yaw. The authors call this the highest rough-terrain speed reported on ANYmal D. — [arXiv 2601.17428](https://arxiv.org/html/2601.17428); [search summary of abstract](https://www.alphaxiv.org/abs/2601.17428)
- Curriculum: each continuous task dimension is split into non-overlapping bins. Learning progress per bin is LP = R_cj(ζ) - R_cj-1(ζ), the change in mean episodic reward between evaluations. Bins are sampled by a softmax over LP with temperature β. — [arXiv 2601.17428](https://arxiv.org/html/2601.17428)
- Flat-only task space: |v_x| in [0, 4.0] m/s, split into eight 0.5 m/s bins. Scaled (rough) task space: |v_x| in [0, 2.5] m/s (5 levels), |v_y| in [0, 0.5] m/s, |ω_z| in [0, 3.0] rad/s (6 levels), 5 terrain types and 4 difficulty levels, giving 600 task instances. — [arXiv 2601.17428](https://arxiv.org/html/2601.17428)
- Terrain types: ascending and descending stairs, uphill and downhill slopes, random rough, and flat. Stair step height runs from 0.05 m (level 0) to 0.20 m (level 3). Slope gradient runs 0 to 0.40. Rough height field is 0.02 to 0.10 m. — [arXiv 2601.17428](https://arxiv.org/html/2601.17428)
- Under a simple hand-crafted curriculum baseline, once higher speeds are introduced, failures contaminate the updates and performance on those task instances degrades severely. — [arXiv 2601.17428](https://arxiv.org/html/2601.17428)
- The policy is perceptive (height map; the paper says 108 samples in the text but lists 275 dims in Table I, an internal inconsistency). The student combines LSTM and MLP modules. Its distillation loss is not given in the text I read. — [arXiv 2601.17428](https://arxiv.org/html/2601.17428)

**Lee, Bjelonic, Hutter et al., "Learning robust autonomous navigation and locomotion for wheeled-legged robots" (Science Robotics 2024, arXiv 2405.01792)**
- Wheeled-legged ANYmal peaked at 5.0 m/s on flat. Average speed over the kilometre-scale urban mission was 1.68 m/s, with mechanical COT 0.16. The text gives a 6.3 m/s hardware bound (45 rad/s joint speed x 0.14 m wheel radius) but the Discussion says "up to 6.2 m/s", so the two figures disagree. — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)
- Low-level training commands: v_x ~ U[-2.5, 2.5] m/s, v_y ~ U[-1.2, 1.2] m/s, ω_z ~ U[-1.5, 1.5] rad/s, resampled with probability 0.005 per step. High-level navigation commands are limited to v_x in [-1.0, 2.0], v_y in [-0.75, 0.75] and ω_z in [-1.25, 1.25]. Joystick terrain tests went up to 2 m/s. No numeric speed on stairs is reported. — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)
- Terrain curriculum: the adaptive terrain curriculum of Lee et al. (2020), using a genetic algorithm with Monte-Carlo scoring. A terrain parameter set is kept only if its expected score lies between thresholds t_l and t_h (values not given). An episode scores 1.0 when velocity-tracking error is below 20% of the commanded speed. Rough terrains follow Miki et al. — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)
- Teacher-student: the PPO teacher gets privileged inputs (noiseless joint states, contacts, terrain normals, contact forces, base velocity, gravity). The GRU student gets noisy, biased IMU, joint states and noisy height scans. Distillation is DAgger-style with L = E[(π_teacher(s_t) - π_student(o_t, h_t))²]. — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)
- Reward terms with stated constants:
  - Linear-velocity tracking: exp(-2.0‖v_xy - v_des‖²) + v_des·v_xy, or 2.0·exp(-2.0‖v_xy‖²) when |v_des| < 0.05.
  - Yaw tracking: exp(-2.0(ω_z - ω_des)²).
  - Body motion: -1.25 v_z² - 0.4|ω_x| - 0.4|ω_y|.
  - Base height: max(0, |h - 0.55| - 0.05).
  - Contact: penalty on any non-wheel contact.
  - LLC episode length: 10 s.

  — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)

**Margolis et al., "Rapid Locomotion via RL" (RSS 2022 / IJRR 2024)**
- Blind Mini Cheetah. Peak 3.9 m/s and sustained mean 3.8 m/s on flat. A 10 m dash on uneven grass took 2.94 s, a 3.4 m/s average. Yaw rate reached 5.7 rad/s. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824); [arXiv abs](https://arxiv.org/abs/2205.02824)
- The main policy was trained only on flat ground. The authors say a blind policy faces a trade-off between flat-ground top speed and robustness on uneven terrain (Fig. 5). — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824)
- Grid Adaptive curriculum: the command distribution p(v_x, ω_z) is a grid with 0.5 m/s x 0.5 rad/s cells, starting at v_x, ω_z in [-1, 1]. When the tracking rewards for a sampled command both exceed a success threshold γ (a constant in (0, 1); no number given), its 4-connected neighbours are added. A uniform v_x in [-4, 4], ω_z in [-5, 5] sampling without a curriculum failed. Tracking reward weights: 0.02 for xy velocity, 0.01 for yaw. — [ar5iv 2205.02824](https://ar5iv.labs.arxiv.org/html/2205.02824); code: [rapid-locomotion-rl](https://github.com/Improbable-AI/rapid-locomotion-rl)

**Other speed/terrain data points**
- Rudin et al. 2021 ("Learning to walk in minutes"), on ANYmal C, used a game-inspired terrain curriculum:
  - Terrain types: flat, slopes, rough, discrete obstacles and stairs, on 8 m tiles. Step height ranges 5 to 20 cm; slope 0 to 25°.
  - Promotion: walking past the tile border raises the level.
  - Demotion: covering less than half the distance implied by the commanded velocity lowers it.
  - Looping: robots that solve the top level are sent back to a random level.
  - The policy is perceptive (108 height samples). On hardware the authors capped linear commands at 0.6 m/s because height-map errors hurt robustness at higher speed.

  — [arXiv 2109.11978](https://arxiv.org/html/2109.11978)
- ANYmal Parkour (Hoeller et al., Sci. Robotics 2024) crosses obstacles at up to 2 m/s. It is hierarchical: a perception module reconstructs obstacles, separate locomotion skills (walk, jump, climb, crouch) are trained first, and a navigation policy then selects and commands them. — [arXiv 2306.14874](https://arxiv.org/abs/2306.14874)
- Barkour (Google, 2023) trains three specialists: fast omnidirectional walking on uneven terrain, slope up/down, and jumping over a board. They are run either by position-based switching or distilled into one "Locomotion-Transformer". The robot finishes the course at about half a dog's speed. Per Google, the generalist's mean Barkour score is slightly lower than switching, with smoother transitions. — [arXiv 2305.14654](https://arxiv.org/abs/2305.14654); [Google Research blog](https://research.google/blog/barkour-benchmarking-animal-level-agility-with-quadruped-robots/). A third-party summary gives a generalist score of 0.73 and 25.8 s; I could not confirm these in the paper — [Lacuna](https://lacuna.tiptreesystems.com/work/barkour-benchmarking-animal-level-agility-with-quadruped-robots/wrk_0d1925d095547fde519ffb0ec9102a96)
- TransCurriculum (arXiv 2603.14156) puts a curriculum over a joint space of commands, terrain and domain-randomisation parameters. It predicts per-bin reward, success and progress from local training history. The abstract reports 6.3 ± 0.2 m/s and 4.1 ± 0.05 m/s on Go1 in simulation; the search snippet does not say which condition each number belongs to. — [arXiv 2603.14156](https://arxiv.org/pdf/2603.14156)
- Joint command x terrain curriculum (Dynamic Legged Ball Manipulation on Rugged Terrains): a joint distribution p_k(c, t) over user command c and terrain difficulty t is updated with a reward-based box-adaptive rule, after Margolis. — [arXiv 2504.14989](https://arxiv.org/pdf/2504.14989)
- Wheeled-legged stair climbers found:
  - ATRos: proprioceptive hybrid walk-drive with energy-aware rewards and stair crossing. — [arXiv 2510.09980](https://arxiv.org/html/2510.09980v1)
  - CTBC: wheeled biped Tron1 climbs 20 cm stairs continuously using feed-forward leg-lift trajectories plus RL. — [arXiv 2509.02986](https://arxiv.org/pdf/2509.02986)
  - Chamorro et al.: blind stair climbing with step reflexes, tested on ANYmal-on-wheels, Go1, Cassie and Ascento; Ascento climbs 15 cm steps on hardware. — [arXiv 2402.06143](https://arxiv.org/abs/2402.06143)

### Inferences
- **Speed-terrain coupling.** Every curriculum that produced fast terrain locomotion couples speed and terrain in the sampling. LP-ACRL uses joint (v, terrain, level) bins. Lee 2024 keeps a terrain only if the robot tracks within 20% of the commanded speed. Rudin's demotion rule uses commanded distance. A flat-only speed stage followed by a low-speed terrain stage never puts high-speed commands on hard terrain, which matches DHAV's failure at 3 m/s on blocks.
- **Concrete recipe from LP-ACRL.** Bin (|v_x| in 0.5 m/s steps up to ~5 m/s) x (course-like terrain types: blocks, stairs, hurdles, drop, flat) x 4 levels, then sample by softmax(LP/β). Flat speed should stay because the flat bins remain in the mix. The coefficients would have to be tuned, since LP-ACRL's β is not in my notes.
- **Wheel scale.** Lee 2024 is the only wheeled-legged RL paper above 2.5 m/s, and its wheel radius is 0.14 m against DHAV's 0.086 m. Blocks or steps of a given height are therefore relatively larger for DHAV. Rough-terrain driving speed should not be expected to transfer one-to-one.

### Gaps
- No numeric stair speed or stair height is given for Lee 2024 in the text I read (Fig. 6C was not machine-readable).
- I could not verify the peak speed of Agile But Safe: neither the abstract nor the project page gives it, and the robot is not named on those pages. — [arXiv 2401.17583](https://arxiv.org/abs/2401.17583); [project page](https://agile-but-safe.github.io/)
- I found no RL paper on Unitree B2W or Go2-W that reports both a speed above 2.5 m/s and stairs. The Go2-W long-distance navigation paper (arXiv 2606.21387) surfaced only as a reference list. — [arXiv 2606.21387](https://arxiv.org/pdf/2606.21387)
- HACL ("History-aware curriculum learning for fast locomotion", arXiv 2505.18429) was found but not read. — [arXiv 2505.18429](https://arxiv.org/pdf/2505.18429)

## Q2. How do papers merge a sprinter and a climber into one policy (teacher-student, distillation, multi-critic, skill switching)?

### Takeaway
Three patterns recur:
1. Train terrain or skill specialists, then distil them into one student with DAgger, using an MSE on actions: Robot Parkour Learning, Barkour, Parkour in the Wild.
2. Keep specialists and switch between them with a learned high-level policy or a safety value: ANYmal Parkour, Agile But Safe.
3. Keep one actor and give it several critics, so that one reward group (for example speed) does not swamp the value estimate.

### Cited Findings
- **Robot Parkour Learning (Zhuang et al., CoRL 2023).**
  - Stage 1: RL pre-training with soft dynamics constraints; robots may penetrate obstacles, and a curriculum reduces the penetration.
  - Stage 2: RL fine-tuning under hard dynamics.
  - Stage 3: DAgger distillation of five privileged teachers (Climb, Leap, Crawl, Tilt, Run) into one depth-image RNN.
  - Results: climbs 0.40 m (1.53x robot height), leaps 0.60 m gaps (1.5x length), crawls under 0.2 m, tilts through 0.28 m slits.

  — [arXiv 2309.05665](https://arxiv.org/pdf/2309.05665); [PMLR v229](https://proceedings.mlr.press/v229/zhuang23a/zhuang23a.pdf)
- **Extreme Parkour (Cheng et al., ICRA 2024)** on A1 with one depth camera.
  - Phase 1: teacher with scandots plus oracle heading.
  - Phase 2: DAgger student from depth, initialised as a copy of the teacher, which also predicts heading.
  - Results: high jump onto 0.5 m (2x hip height), long jump 0.8 m (2x length).

  — [project/paper PDF](https://extreme-parkour.github.io/resources/parkour.pdf); [arXiv 2309.14341](https://arxiv.org/pdf/2309.14341); [poster](https://tenhearts.github.io/assets/pdf/parkour_poster.pdf)
- **Parkour in the Wild (ETH, ANYmal D, arXiv 2505.11164).**
  - Nine terrain experts with elevation maps, each needing its own curriculum and reward tuning.
  - DAgger distillation minimises Σ_t ‖a_student - a_expert‖², with zero-mean Gaussian action noise during data collection (σ not given).
  - The student is then RL fine-tuned on the 9 original terrains plus 15 terrains built from real rubble scans.

  — [arXiv 2505.11164](https://arxiv.org/html/2505.11164v1)
- **Barkour** distils specialists into a causal Transformer by behaviour cloning on simulation rollouts. The generalist roughly matches specialist switching and gives smoother gait transitions. — [arXiv 2305.14654](https://arxiv.org/abs/2305.14654); [blog](https://research.google/blog/barkour-benchmarking-animal-level-agility-with-quadruped-robots/)
- **Agile But Safe (He et al., RSS 2024).** An agile policy and a recovery policy are switched by a learned reach-avoid value network. The agile policy runs while the value is below a threshold; otherwise the recovery policy tracks twist commands chosen to lower that value. — [project page](https://agile-but-safe.github.io/); [arXiv 2401.17583](https://arxiv.org/abs/2401.17583)
- **Multi-critic PPO.**
  - Rewards are split into groups (e.g. locomotion, manipulation, contact schedule). Each group gets its own critic and advantage; the advantages are normalised and summed for one PPO actor. This handles a mix of dense tracking and sparse rewards. — [arXiv 2507.08656](https://arxiv.org/html/2507.08656)
  - A unified critic let the locomotion reward dominate early training. — [arXiv 2606.11891](https://arxiv.org/html/2606.11891v1)
  - HRA-style multi-head critics per reward component have been used for bipedal locomotion. — [arXiv 2107.01908](https://arxiv.org/pdf/2107.01908)
- **Terrain-specialised policies** (arXiv 2509.20635) was found as a related lead and not read. — [arXiv 2509.20635](https://arxiv.org/pdf/2509.20635)

### Inferences
- DHAV already has a sprinter (5.1 m/s on flat) and a robust low/mid-speed policy. One option is a DAgger student, on course-like terrains, supervised by whichever teacher is "assigned" to each terrain: the sprinter on flat and gentle rough, the robust policy on blocks, stairs and the drop. This is the Parkour-in-the-Wild recipe without exteroception.
- **Caveat on blindness.** A blind student cannot know which teacher applies before contact. Assignment would have to come from the course layout or position, as in Barkour's switching baseline, or the student has to learn a single compromise.
- **Multi-critic is cheap to add.** One critic for the speed-tracking group and one for the stability/terrain group would stop the speed term from swamping the advantage on terrain tiles.

### Gaps
- None of the distillation papers report the top flat speed of the distilled student against the specialist sprinter, so the speed cost of distillation is unquantified.
- I found no published coefficients for mixing multi-critic advantages beyond "normalise and sum".

## Q3. Which fine-tuning methods preserve old skills? Exact loss forms and coefficients.

### Takeaway
Wołczyk et al. (ICML 2024) show that RL fine-tuning forgets pre-trained skills on states the new phase does not visit early, which is what a flat-only speed fine-tune does to terrain states. The fixes that worked:
- **BC on a buffer of old-skill states.** Best when the fine-tune does not visit those states.
- **Kickstarting (KL to the old policy on the current policy's states).** Best when the agent starts close to the expert's states.
- **Terrain mixing during fine-tuning.** Parkour in the Wild kept old-terrain success when the new terrain was only 3% of samples.

A KL term computed only on new-task (flat) states does not protect terrain behaviour.

### Cited Findings
- **Forgetting of Pre-trained Capabilities (FPC).** During fine-tuning the model deteriorates on parts of the state space it handled well after pre-training but does not visit early in fine-tuning. Vanilla fine-tuning often failed to beat training from scratch. — [arXiv 2402.02868](https://arxiv.org/html/2402.02868); [PMLR v235](https://proceedings.mlr.press/v235/wolczyk24a.html); [project](https://sites.google.com/view/finetune-rl-without-forgetting)
- **Exact auxiliary losses (Wołczyk et al.).** π* is the pre-trained policy and θ* its weights. — [arXiv 2402.02868](https://arxiv.org/html/2402.02868)
  - EWC: L_aux(θ) = Σ_i F_i (θ*_i - θ_i)², with F the diagonal Fisher.
  - BC: L_BC(θ) = E_{s~B_BC}[ KL(π*(s) ‖ π_θ(s)) ], where B_BC holds states from the pre-training distribution.
  - Kickstarting (KS): L_KS(θ) = E_{s~π_θ}[ KL(π*(s) ‖ π_θ(s)) ], on states visited by the current policy.
  - Episodic memory: keep pre-training transitions in the replay buffer (off-policy only).
- **NetHack coefficients (Wołczyk et al.).** KS: weight 0.5, decayed by 0.99998 per train step. BC: weight 2.0, no decay. EWC: 2·10⁶. — [arXiv 2402.02868](https://arxiv.org/html/2402.02868)
- **Which method wins (Wołczyk et al.).** KS was best on NetHack, where the agent starts close to the expert. BC was best on Montezuma's Revenge and RoboticSequence, which have a state-coverage gap: BC keeps rehearsing "far" states the online policy has not reached yet. KS fails there because it only matches outputs on states the fine-tuned policy visits. — [arXiv 2402.02868](https://arxiv.org/html/2402.02868)
- **PPF (humanoid locomotion).** Adds a supervised regulariser to PPO: L = E[ ℓ_PPO(θ, σ) + w ‖a^E - μ_θ(s)‖² ]. The authors note a fixed w can cap RL improvement, so their MAR scheme adapts w to how far the model-based expert's assumptions are violated. They also say an earlier quadruped method (IFM) often forgot catastrophically because fine-tuning was unconstrained. — [arXiv 2504.09833](https://arxiv.org/html/2504.09833)
- **Parkour in the Wild (ANYmal D).** Naive RL fine-tuning of the distilled policy degrades it steadily. The authors stabilise it with three measures (values not given): action noise during distillation plus a lower initial policy std, conservative RL hyperparameters, and critic pre-training with the policy frozen. With no KL or BC term, old-terrain success held after adding a new terrain at 3% of samples: Walk 99.3 → 100.0, Climb 98.1 → 99.5. The authors say keeping a diversity of training terrains seems important. — [arXiv 2505.11164](https://arxiv.org/html/2505.11164v1)
- **ExT (excavation, not legged).** A KL penalty to the pretrained prior during RL fine-tuning reduced drift. Its effect on out-of-distribution performance was small: -0.6%, -0.4% and +1.3%. I have this from a search summary only. — [arXiv 2509.14992](https://arxiv.org/pdf/2509.14992)
- **"RL Forgets!" (LLM/VLM setting).** Argues that standard KL is mismatched to forgetting, because it is computed on current-task data while forgetting comes from drift on prior-task distributions. Proposes sparse regularisation of parameter movement instead. — [arXiv 2607.04364](https://arxiv.org/html/2607.04364v2)
- **Walk the PLANC (humanoid stepping stones).** BC warm-start of the student, then PPO on the full curriculum with the same reward and no teacher term. — [arXiv 2601.06286](https://arxiv.org/pdf/2601.06286)

### Inferences
- **The DHAV speed fine-tune is the "state coverage gap" case.** Terrain states are "far" states that flat-only fine-tuning never visits. The literature points to BC (KL or MSE to the old robust policy on a buffer of states from its own terrain rollouts) or to mixing terrain tiles into the fine-tune. KS / on-policy KL on flat rollouts alone would not protect terrain skills.
- **Practical form for Gaussian PPO.** Add λ_BC · E_{s~B_terrain} ‖μ_θ(s) - μ_old(s)‖², the PPF form with the old policy as expert, to the PPO loss. Starting values could follow Wołczyk's NetHack scale (BC 2.0, KS 0.5 with decay). Those come from a different domain (APPO on NetHack) and are not validated for locomotion.
- **Cheapest fix.** Keep, say, 30-50% of envs on the previous terrain curriculum during the speed fine-tune and use a joint speed x terrain sampler (Q1), and optionally warm up the critic first. Parkour in the Wild needed no regulariser once terrain diversity was kept. The 30-50% split is my guess; the 3% figure in the paper is the share of the new terrain, not of the old.

### Gaps
- I did not find Wołczyk's coefficients for RoboticSequence or Montezuma (the page was truncated).
- PPF's value of w and ExT's KL coefficient were not found.
- I found no legged-robot paper that quantifies flat-speed loss or terrain forgetting for a flat-only speed fine-tune specifically.

## Q4. How do blind (proprioceptive-only) policies do on stairs at speed compared with height-scan policies?

### Takeaway
Blind policies climb moderate stairs, but they have to feel the step before reacting, which limits speed and step height. Perceptive policies handle higher steps and keep pace. The best evidence:
- Miki 2022: blind baseline fails from about 20 cm; perceptive handles up to 30.5 cm.
- DreamWaQ++ stair race: the blind controller lost pace after 20 m.
- Rudin 2021 shows perception has its own speed limit: height-map errors forced a 0.6 m/s hardware cap.

Every published stair speed of 2.5 m/s or more used height scans (LP-ACRL).

### Cited Findings
- **Miki et al. 2022 (Science Robotics).** The abstract says proprioception-only control severely limits locomotion speed, because the robot must physically feel the terrain first. The perceptive controller (attention-based recurrent encoder over proprioception plus exteroception) finished an hour-long Alps hike in the time recommended for human hikers. — [arXiv 2201.08117](https://arxiv.org/abs/2201.08117)
- **Miki et al., step heights.** The proprioceptive baseline's success dropped at 20 cm, where the front legs started getting stuck on the step. The perceptive controller reliably crossed steps up to 30.5 cm. I have these numbers from a search summary of the paper. — [arXiv 2201.08117 PDF](https://arxiv.org/pdf/2201.08117)
- **DreamWaQ++ 50-stair race** (30 m horizontal, 7.4 m vertical). DreamWaQ++ finished in 35 s. The blind controller managed only 20 m before losing pace (dragging feet on stair edges), and the built-in controller failed at 6 m. DreamWaQ++ kept high success on stairs approaching 30 cm rises, against about 20 cm for a visual baseline. — [DreamWaQ++ page](https://dreamwaqpp.github.io/); [arXiv 2409.19709](https://www.alphaxiv.org/abs/2409.19709v1)
- **Hollow stairs.** The blind HIMLoco baseline failed completely on all hollow (open-riser) stairs. Unitree's built-in blind RL climbed a 37° stair 70% of the time. — [StairMaster arXiv 2606.25765](https://arxiv.org/html/2606.25765v1)
- **Blind step-height benchmarks** cited in arXiv 2409.15780:
  - ANYmal 16.8 cm (step-to-leg ratio 0.27).
  - A1 15 cm (0.38).
  - Go1 25 cm (0.59).

  — [arXiv 2409.15780](https://arxiv.org/pdf/2409.15780)
- **Chamorro et al.** use an asymmetric actor-critic: the critic gets privileged terrain information, and the actor learns "step reflexes" from proprioception alone. Tested on wheeled-legged ANYmal and Ascento; Ascento climbs 15 cm steps on hardware. — [arXiv 2402.06143](https://arxiv.org/abs/2402.06143)
- **Rudin 2021.** The perceptive ANYmal C policy was capped at 0.6 m/s on hardware because height-map errors caused robustness problems at higher speed. — [arXiv 2109.11978](https://arxiv.org/html/2109.11978)
- **Lee 2024 (wheeled-legged).** The student consumes noisy height scans, and the authors randomise height-map noise for robustness. — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)

### Inferences
- **Feeling the step costs distance.** For a blind DHAV, the first contact with a step riser happens at speed v, and the policy then needs some reaction time t_r to lift. The horizontal distance covered meanwhile is v·t_r: about 0.06 m at 1 m/s versus 0.18 m at 3 m/s, if t_r = 60 ms (a placeholder, not measured). This plausibly explains why stairs trained only up to ~1 m/s fail at higher speed.
- **DHAV's evaluation has a fixed layout.** A cheap stand-in for exteroception is a terrain-type or course-phase input, or a learned contact-triggered stair mode (Chamorro, CTBC). Real height scans in the training sim are another option if the evaluator allows them. This is untested here.
- **Stair speed ceiling.** Without perception, published evidence suggests stair speeds well below 2.5 m/s. I found no blind stair result above roughly 1 m/s with a quoted speed.

### Gaps
- I did not retrieve the original DreamWaQ (arXiv 2301.10602) or HIMLoco (arXiv 2312.11460) stair speeds or step heights.
- I found no study that sweeps commanded speed against stair success for a blind policy.

## Q5. Drop landing: which reward and termination designs let a quadruped survive 1-2 m drops?

### Takeaway
Most published RL work on drops of 1 m or more is in simulation or low gravity. Hardware 2 m drops on Mini Cheetah used a model-based optimal controller, not RL. The RL recipes that work share four elements:
- A curriculum on drop height, initial forward velocity and pitch rate.
- Phase-aware rewards for flight, touchdown and post-landing.
- An explicit impact or contact-force penalty, or a reward for deceleration.
- Body-part contact penalties rather than terminations.

For comparison, the wheeled ANYmal (Lee 2024) only drove down about 60 cm.

### Cited Findings
- **Curriculum Learning for Landing of Quadruped Robots** (Karan, Borate, Vadali, ACM 2025). PPO in Isaac Lab, with a curriculum over forward velocity, body height and height-dependent initial pitch rate. Per the search snippet, the reward includes landing +5.0, impact penalty -4.0 and torso-height penalty -4.0. Landings succeed from heights up to 4 m, about 9-10x robot height. The full text was paywalled (HTTP 403), so these numbers come from search snippets. — [ACM DL](https://dl.acm.org/doi/10.1145/3787370.3787424)
- **Real-time optimal landing control, MIT Mini Cheetah** (model-based, not RL). Safe landing from 2.5 m free drop in simulation and 2 m on hardware, by choosing touchdown posture and contact-force profiles. — [arXiv 2110.02799](https://arxiv.org/pdf/2110.02799)
- **Reactive Landing Controller, Go1** (optimisation-based, proprioceptive only). Models the robot as a variable-height springy inverted pendulum. Its requirements include no bounce after landing and bounded impact forces. Go1 recovered from falls with horizontal velocities up to 3 m/s in simulation. Hardware drops are reported from 0.6-0.8 m (search summary). — [arXiv 2305.07748](https://awesomepapers.io/robotics/papers/2305.07748); [ResearchGate](https://www.researchgate.net/publication/370775523_Reactive_Landing_Controller_for_Quadruped_Robots)
- **Tailed A1.** A 3-DoF tail reorients the body in mid-air (zeroing 30° pitch and roll), and the robot lands safely from 1 m. — [arXiv 2209.15337](https://arxiv.org/pdf/2209.15337)
- **Towards Quadrupedal Jumping and Walking.**
  - The policy tracks the jump phase (stance, flight, landed) and applies phase-specific rewards.
  - Ground contact forces are regularised to reduce actuator load.
  - Soft impacts are encouraged by rewarding body deceleration along the direction of motion, up to a threshold a_max.
  - The sparse jump reward is densified using projectile motion.

  — [arXiv 2510.24584](https://arxiv.org/html/2510.24584v1)
- **Co-jump.** Penalises calf, thigh and base contact (indicator on force > 1, weight -0.8). Adds rewards for keeping foot contact through landing and for post-landing stabilisation. Gravity is reduced at first to ease exploration. — [arXiv 2602.10514](https://arxiv.org/pdf/2602.10514)
- **TO + RL terrain-adaptive landing.** Relaxing the joint-tracking reward during landing lets compliant joints adapt; early touchdown of one foot tilts the base and causes landing failure. — [arXiv 2509.12776](https://arxiv.org/html/2509.12776)
- **Cat-like jumping (SpaceBok, low gravity).** Off-the-shelf deep RL using the limbs alone for attitude control. — [ResearchGate](https://www.researchgate.net/publication/352386274_Cat-Like_Jumping_and_Landing_of_Legged_Robots_in_Low_Gravity_Using_Deep_Reinforcement_Learning)
- **PIE parkour (DEEP Robotics Lite3).** Leapt onto and off 0.75 m steps, about 3x robot height. Cited via a 2026 review; I did not confirm it in the PIE paper itself. — [Frontiers review](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2026.1855550/full); [arXiv 2408.13740](https://arxiv.org/abs/2408.13740)
- **Wheeled-legged ANYmal (Lee 2024).**
  - Drove down a ~60 cm table; the front wheels regained balance after landing.
  - Traversed a ~40 cm block.
  - On a variable step from 0 to 50 cm, it handled higher steps descending than ascending; the per-speed limits are in Fig. 6C, which I could not read.

  — [arXiv 2405.01792](https://arxiv.org/html/2405.01792v1)

### Inferences
- **Impact speed (my arithmetic).** Free-fall impact speed is v = sqrt(2gh): about 4.4 m/s for 1 m and 6.3 m/s for 2 m. DHAV's 2 m drop is about 4.5x its 0.44 m standing height. If the legs absorb the impact over a stroke d, mean deceleration is v²/(2d). For d = 0.2 m that is about 98 m/s² (~10 g) at 2 m. The PD gains and torque limits must allow that, and the policy must have been trained on such impacts.
- **Why every model fails the 2 m drop.** Probably none of them ever saw drops in training, and terminations on base contact or tilt kill learning. A fix following the ACM / Co-jump / jumping papers:
  1. Add drop tiles with a height curriculum (0.2 → 2.0 m).
  2. Randomise approach speed.
  3. Add a phase-aware impact penalty (peak contact force, or rewarded deceleration).
  4. Penalise rather than terminate non-wheel/foot contact.
  5. Relax tracking and orientation terms during flight and for ~0.5 s after touchdown.
  6. Keep a torso-height or base-height term only after landing.
- **Rolling off the edge.** Lee 2024's base-height term, max(0, |h - 0.55| - 0.05), would also need a grace window. For a wheeled robot, driving off the drop with some forward velocity, as the Reactive Landing Controller handled in simulation, may be easier than a vertical drop, because wheels can roll out the horizontal momentum.

### Gaps
- I found no hardware RL result for a 2 m drop on any quadruped. The ACM 4 m result is simulation, and its full reward table was not accessible.
- I found no wheeled-legged paper that studies drops above ~0.6 m.
