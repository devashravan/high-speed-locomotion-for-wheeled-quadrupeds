# Steer, Search, Distil: Constrained Optimisation of Rule Teachers for Improving a Trained Locomotion Policy

*Draft, 3 December 2026 (revised the same day: §5.11 corrects the 25° results, which had been scored in the wrong
frame). Method description and first case study for the DHAV-Hy wheeled quadruped. All numbers come from simulation
(MuJoCo) and are traceable to files listed in Appendix B. References in square brackets; entries marked † were not
re-verified online while writing this draft.*

---

## Abstract

Deep reinforcement learning (RL) produces locomotion policies that are fast and robust inside their training
distribution but hard to improve further: more reward shaping is slow and often breaks behaviours that already work.
A common practical alternative is to wrap the trained policy in a small hand-written rule (a *teacher*), evaluate
the wrapped policy, and distil it back into the network by imitation on the student's own rollouts. The design of
these rules, which signal they act on, when they switch on, and how strong they are, is usually done by hand, one
knob at a time.

We describe **Steer–Search–Distil (SSD)**, a procedure that turns teacher construction into a small, constrained,
statistically controlled design problem. (i) **Steer:** a teacher is a parametric *steering operator* applied to a
frozen parent policy. It acts on the policy's own input channels (command, perceived speed, perceived wheel speed,
perceived gravity), on its outputs (offsets, stroke gains, timing), or routes outputs between two passes of the
network. Smooth context gates confine it to the situation it is meant for, and a zero amplitude gives back the parent
exactly. (ii) **Search:** the operator's parameters are screened with Morris elementary effects [1, 2] and tuned with a
local response-surface design [4] against a speed objective, continuous safety margins and hard-event vetoes, using
common random numbers for comparisons [22] and fresh seeds for decisions. (iii) **Distil:** the selected teacher is
copied into the network with PPO plus an on-policy imitation term [26, 28, 44], and the fraction of the teacher's gain
that the student keeps is measured.

In a case study on slope climbing, the parent policy climbs a 15° incline at 2.3 m/s on its wheels alone. A
perception-steering operator found by SSD raises the uphill speed on 15° at command 7 m/s to 3.6–4.0 m/s, with the
closest body-to-body distance at 41 mm or more on fresh seeds; the hand-picked value of the same rule violated the
38 mm clearance floor on every three-seed set. The fitted response surface predicted the constrained optimum to within
0.01 m/s and 0.2 mm. The case study also contains a failure of our own setup that we report in full: the first
objective scored the robot's forward speed in its own frame and every test started perfectly aligned, so on 25° the
search rewarded a gait that turned up to 140° off the fall line and climbed slower than the parent. Re-scoring in the
task frame (uphill progress), adding start-heading perturbations and a heading margin exposed the instability within an
hour and led to a teacher that climbs 25° straight (1.66 vs 1.53 m/s, heading within 9° from a 5° start). We turn
this into three rules for the method's first stage. Two further negative results show that the procedure stops early
when tuning cannot pay.

---

## 1. Introduction

### 1.1 The problem

Our robot, DHAV-Hy, is a 16-degree-of-freedom wheeled quadruped: three leg joints and one driven wheel per leg. Its
controller is a single blind neural network that maps a 6-frame history of proprioception and the operator's velocity
command to 16 actuator targets at 50 Hz. The network was trained in 57 stages of PPO [44] and imitation. Late stages
improve it with **rule teachers**: the parent network is wrapped in a short program, for example "in the straight
sprint, lengthen the rear-knee stroke by 10 %", and the wrapped policy's actions become imitation labels for the next
stage.

These teachers worked. They raised the 100 m dash peak from about 6.0 to 6.9 m/s and fixed obstacle entry at speed.
But each one was built the same way: diagnose a failure, write a rule, try two to five values of its main knob around
one starting point, keep the largest value that passed the safety checks, then distil. This has three weaknesses:

1. **Values are not defensible.** "+10 %" or "+4 m/s" were picked by hand. Other knobs of the same rule (where it
   switches on, how fast it fades in) were never searched.
2. **Single-seed decisions fail later.** A value that passes on one seed can fail on others. In our case study the
   hand-picked value had 38.4 mm clearance on seed 0 and 31–36 mm on every other seed set.
3. **Interactions are invisible.** One-at-a-time tuning around one point cannot see that a knob matters only when
   another knob is high.

### 1.2 Idea

A trained policy already contains many behaviours that are only *triggered* in some contexts. Our parent, for
example, strides with its legs above about 4–5 m/s of its own speed estimate and rolls on its wheels below. A
low-dimensional operator that changes what the policy *perceives*, or reshapes what it outputs, can trigger such a
behaviour in a new context without any training. Choosing that operator is a small black-box optimisation problem
with constraints. It can be solved with standard designed-experiment tools that cost a few hundred simulator runs,
and the result is a teacher whose parameters are measured, not guessed.

### 1.3 Contributions

1. **A formalism of steering operators** for frozen policies: input (perception and command) steering, output
   shaping, two-pass routing, and smooth context gates, all with an exact identity point (§3).
2. **A staged procedure** with explicit budgets: diagnose, define the box and panel, characterise noise, screen,
   fit a local response surface, confirm, recheck on fresh seeds, qualify, distil, measure retention (§4).
3. **A case study** (slope climbing) in which SSD found a teacher that meets every margin where the hand-picked one
   did not, and whose optimum the fitted surface predicted accurately (§5).
4. **Two negative results** (top-speed push recovery; a mature sprint rule) in which the same discipline showed
   quickly that tuning would not help, and why (§6).
5. **A documented failure of the objective** (§5.11): a search that optimised the wrong quantity, how it was caught,
   and the checklist that prevents it.

---

## 2. Background and related work

**Teacher–student distillation in locomotion.** Privileged teachers distilled into deployable students are standard
in legged locomotion [29, 30]. Imitation on the student's own state distribution, DAgger [26], avoids
compounding errors. Combining an imitation loss with the RL loss is known as kickstarting [28], and copying one
network into another as policy distillation [27]. Our copy stage is PPO [44] plus a DAgger-style imitation term. The
difference here is the *teacher*: not a separately trained network, but the student's own parent with a small rule.

**Improve-then-imitate loops.** Expert Iteration [31] and AlphaGo Zero [32] alternate a search-based improvement
operator with imitation of its output. Guided Policy Search [33] uses a trajectory optimiser to supply better
behaviour that a network absorbs. SSD has the same loop shape. Its improvement operator, however, is a rule tuned
offline over whole rollouts, not a search at every state.

**Corrections around a policy.** Residual policy learning [34, 35] adds a learned correction to a fixed controller.
Policies modulating trajectory generators [36] have a learned policy adjust a hand-designed gait generator. SSD is
the mirror image: a hand-designed, low-dimensional correction on top of a learned policy, with its parameters found
by search.

**Searching a few inputs of a frozen policy.** Strategy Optimization [37] trains a policy with an extra
low-dimensional input, freezes the weights and searches that input with CMA-ES [21] for task return; later work uses
Bayesian optimisation for the same search on a real biped [39] and inside training on a quadruped [38]. Related
latent-search methods exist [40, 41]. These are the closest published precedents for our *search step*. In SSD the
searched quantities are not a trained latent but offsets on channels the policy already reads, such as its own speed
estimate. The result is distilled rather than kept as a test-time controller.

**Gait and controller parameter optimisation.** Tuning parametrised gaits from rollouts has a long history:
finite-difference policy gradient on an AIBO [5], Gaussian-process optimisation on the same robot [6], Bayesian
optimisation comparisons on a biped [7] and a snake robot [8], CMA-ES on a quadruped [9], Bayesian optimisation with
domain features [11], and safe Bayesian optimisation on a Unitree Go1 [10].

**Constrained and safe optimisation.** Constrained Bayesian optimisation models objective and constraints
separately [15, 16]; noisy expected improvement handles noisy objectives and constraints and batches [17]; trust-region
methods scale to more dimensions [18, 19]; BoTorch provides implementations [20]. SafeOpt [12, 13] and stagewise
variants [14] never evaluate a point that is not certified safe. That matters on hardware, where a bad trial can
damage the robot. In simulation a failed trial costs about 20 s and is informative, so SSD uses *constrained*, not
*safe*, optimisation.

**Design of experiments.** Response-surface methodology [4] fits low-order models to designed local experiments.
Elementary-effects screening [1], with improved trajectory selection [2], ranks many inputs by importance and flags
interactions at a cost linear in their number. Variance-based indices [3] quantify interactions more fully at
higher cost.

**Noise handling.** Comparing policies on identical random scenarios (common random numbers) is the basis of
PEGASUS [22] and of Bayesian optimisation with common random numbers [23]. Racing [24] and successive halving [25]
allocate more trials only to promising candidates.

**What we did not find.** A literature search (39 papers verified) found no work that (a) searches a hand-written,
low-dimensional correction around a trained locomotion policy under several constraints, (b) distils it into the
policy, and (c) repeats. Each piece exists; the combination is what we propose.

---

## 3. Problem formulation

### 3.1 Parent policy

The parent policy $\pi_0$ maps an observation history $o_t$ to an action $a_t$. The observation is a concatenation
of named channels, each with an $H$-frame history ($H = 6$ here):

| Channel | Symbol | Example |
|---|---|---|
| Velocity command | $c = (v_x^*, v_y^*, \omega_z^*)$ | operator asks for 7 m/s forward |
| Base angular velocity | $\omega$ | from the IMU |
| Projected gravity | $g$ | gravity direction in the body frame (tilt) |
| Joint positions, velocities | $q, \dot q$ | includes wheel speeds |
| Previous action | $a_{t-1}$ | |
| Pose command | $p^*$ | body height, pitch, roll |

Inside the network, a small frozen **estimator** $E$ computes the body velocity $\hat v = E(o_t)$ from
proprioception, since the robot has no velocity sensor. The actor reads the observations and $\hat v$. The action
holds position targets for the 12 leg joints and velocity targets for the 4 wheels.

### 3.2 Steering operators

A teacher is
$$\pi_\theta(o) \;=\; R_\theta\big(\,\pi_0(G_\theta(o)),\; \pi_0(o)\,\big),$$
where $G_\theta$ transforms the inputs (including $\hat v$) and $R_\theta$ transforms or routes the outputs. Every
operator is confined to a context by a **gate** $\gamma(o) \in [0, 1]$, a product of smooth ramps on scalar context
signals:
$$\gamma(o) = \prod_k \operatorname{ramp}\big(x_k(o);\, s_k, w_k\big), \qquad
\operatorname{ramp}(x; s, w) = \operatorname{clip}\!\left(\tfrac{x - s}{w}, 0, 1\right).$$
Each ramp has a **start** $s_k$ (where it begins to act) and a **width** $w_k$ (how gradually it reaches full
strength). Typical context signals are the commanded speed, the policy's own speed estimate, the incline from
projected gravity, the yaw command and a body-shake measure.

Operator families used so far:

| Family | Form | Example from our lineage |
|---|---|---|
| Command steering | $c' = c + \beta\,\gamma\,e$ | show 7.45 m/s when 7 is commanded, only once already fast |
| Perception steering | $x' = x + \beta\,\gamma$ for $x \in \{\hat v, \text{wheel speed}, g, \dots\}$ | speed estimate +3.5 m/s uphill (§5) |
| Output offset | $a' = a + \beta\,\gamma\,\Delta$ | rear calf +0.03 rad at top speed |
| Stroke gain | $a' = m + (1 + \kappa\gamma)(a - m)$, $m$ a centre | rear-knee stroke +10 % in the sprint |
| Timing lead | $a' = a + \ell\,\gamma\,(a_t - a_{t-1})$ | rear-thigh lead |
| Two-pass routing | legs from $\pi_0(G_\theta(o))$, wheels from $(1-m)\,\pi_0(G_\theta(o)) + m\,\pi_0(o)$ | legs see faster wheels, wheels keep their own command |
| Clamp | $a'_j = \min(a_j, a_j^{\max})$ in the gate | wheel speed target ≤ 41 rad/s |

Design properties we require:
- **Identity point:** zero amplitude gives $\pi_\theta = \pi_0$ exactly, so the parent is always a feasible
  reference.
- **Locality:** outside its gate the teacher is the parent, so behaviour elsewhere is untouched.
- **Symmetry:** the operator is applied inside the policy's left–right mirror averaging.
- **Learnability:** the operator uses only what the student can observe (its own observation history and estimate),
  so the student can, in principle, represent the teacher.

### 3.3 Objective, margins and hard events

A **panel** $\mathcal S$ is a fixed set of scenarios (terrain, command, duration) chosen so that every parameter can
act. For a setting $\theta$ and seed $\xi$ each scenario run yields:
- performance $f_s(\theta, \xi)$, measured **in the task's frame**, e.g. mean progress up the incline in a fixed
  window (not the robot's speed in its own body frame, see §5.11);
- continuous **margins** $m_i(\theta, \xi)$, e.g. smallest body-to-body distance minus its floor, wheel speed target
  cap minus the target, torque headroom, and **every behaviour the change could degrade**, such as heading error on a
  straight command;
- **hard events** $h(\theta, \xi) \in \{0, 1\}$: fall, self-contact, failing to finish.

The design problem is
$$\max_{\theta \in \Theta}\; J(\theta) = \mathbb E_{s,\xi}\big[f_s(\theta, \xi)\big]
\quad \text{s.t.} \quad \min_{s,\xi} m_i(\theta, \xi) \ge \delta_i \;\; \forall i, \qquad
\textstyle\sum_{s,\xi} h(\theta, \xi) = 0,$$
over a box $\Theta$ that contains the identity. Margins use the **worst** run, because the deployed robot must meet
the floor on every run, not on average. The reserves $\delta_i$ absorb fresh-seed scatter.

### 3.4 Distillation and retention

The student $\pi_1$ starts from $\pi_0$ and is trained by PPO with an added imitation loss toward $\pi_\theta$ on
states the student itself visits (DAgger-style relabelling). For each reported quantity $y$, **retention** is
$$\rho_y = \frac{y(\pi_1) - y(\pi_0)}{y(\pi_\theta) - y(\pi_0)}.$$
It is reported only where the teacher's gain is clearly larger than seed noise. The student must also pass every
margin and hard-event check independently: a clipped teacher label does not guarantee a clipped student output.

### 3.5 Generations

The accepted student becomes the next parent, the identity is re-centred on it, and the loop repeats. Rules already
distilled live in the weights, so later operators are *increments* around the new identity.

---

## 4. Method: Steer–Search–Distil

### Stage 0. Diagnose and propose a structure (human step)

The optimiser tunes a rule; it does not invent one. Stage 0 turns a measured failure into a hypothesis about which
channel to steer, backed by physics or traces. Example (§5.2): the parent climbs on wheels only. The wheels are at
their speed limit, and the legs barely move (thigh joint rate 0.07 rad/s against 2.0 for an older model that strides
uphill). Hypothesis: the striding gait is keyed to the policy's speed estimate and never switches on uphill. Proposed
operator: raise the perceived speed, gated on incline and command.

### Stage 1. Define the box, the panel and the outputs

- **Box.** Every parameter of the operator with bounds around the identity: amplitudes, every gate start and width,
  routing shares. Bounds come from physics (e.g. gate starts in degrees of incline) and from earlier hand-screens.
- **Panel.** Scenarios that **excite every parameter**, not only the target scenario. Gate starts and widths cannot
  be identified from runs where the gate is always fully on. Include:
  - target cells (e.g. 15° and 25° at commands 3, 5, 7);
  - transition probes inside each ramp (e.g. 8° and 11° inclines; a command inside the command ramp);
  - off-target probes where the operator must stay silent (obstacle runs).
- **Outputs.** One objective with a fixed scoring window, continuous margins, hard events, and **exposure**: the
  share of time the gate is on in off-target scenarios.
- **Checklist (added after §5.11).**
  1. *Score in the task's frame.* Progress toward the goal (world uphill distance, distance along the track), not a
     body-frame speed. A robot driving across a slope keeps a high body speed.
  2. *Perturb, do not only replay nominal starts.* Add small initial errors and disturbances on both sides (start
     heading ±5°, a lateral push) and runs long enough for slow instabilities to grow. A gait that is unstable to
     small errors looks perfect from a perfectly aligned start.
  3. *Make every degradable behaviour a margin,* not only the obvious safety limits: heading drift, lateral drift,
     roll. An optimiser trades away whatever it is not told to keep.
  4. *Look at the behaviour early.* One viewer run of the best candidate before the grid would have shown the turn.
  5. *Probe each bound alone before screening (added after the smoothing screen, §5.12).* Run every parameter by
     itself at the strict end of its range, all others at identity. If one parameter alone already breaks a hard
     margin, shrink its range until it does not. Otherwise most of the screen lands in a collapsed regime: in our
     smoothing screen 0 of 64 settings met the speed margins (median peak 5.28 vs 6.91 m/s), because a joint-gap
     bound below the parent's own sprint gap starved the gait. The effects measured there describe the collapsed
     robot, not the trade-off of interest. A bound taken from the parent's own operating statistics (e.g. its p99
     target-to-joint gap) is the natural starting edge.

### Stage 2. Characterise noise and the simulator

- Run the parent and the hand-picked point on 3 seeds. Measure per-seed spread of the objective and of each margin.
  It sets how many seeds each later stage needs and how big a reserve $\delta_i$ must be.
- If more than one machine is used, run the same settings on both and compare run by run. In our case short slope
  runs were reproducible to three decimals across machines, while 100 m obstacle runs diverged (pass/fail swapped),
  so single obstacle runs carry no information about a rule.

### Stage 3. Screening by elementary effects (Morris / Campolongo)

**Purpose:** find which of the $d$ parameters matter for the objective and for each margin, and whether they act
alone or interact. This must be done over the whole box, not around one point.

**Design.** Scale each parameter to $[0, 1]$ and allow $p$ levels $\{0, \tfrac{1}{p-1}, \dots, 1\}$. The step is
$\Delta = \frac{p}{2(p-1)}$, which is $2/3$ for $p = 4$. A **trajectory** starts at a random grid point and moves
**one parameter at a time, in random order, by $\pm\Delta$**, until every parameter has moved once. So it has
$d + 1$ points, and each move gives one **elementary effect**
$$EE_i = \frac{y(x + \Delta e_i) - y(x)}{\Delta}$$
for parameter $i$ at a different place in the box. With $r$ trajectories, each parameter gets $r$ effects:
- $\mu_i^* = \frac{1}{r}\sum |EE_i|$ is its importance;
- $\sigma_i$, the spread of $EE_i$, flags nonlinearity or interaction: the effect depends on where the other
  parameters are.

**Budget.** $r(d+1)$ settings. Recommended $r = 8$–$10$. For $d = 6$ and $r = 8$ that is **56 settings**. Following
Campolongo et al. [2], generate a large pool of random trajectories (we used 400) and keep the $r$ that are most
spread out (maximum summed pairwise distance), so the box is covered evenly.

**Decisions.**
- Keep a parameter if it moves the objective *or any binding margin* or the off-target exposure.
- Freeze the rest at physically sensible values.
- Large $\sigma_i$ means the next stage must cross that parameter with others.

### Stage 4. Local design and response surfaces

On the $k \le 3$ kept parameters, run a small full factorial (three levels each, $3^k$ points) or a face-centred
composite design, with $n = 3$ seeds per point. Fit a quadratic per output:
$$\hat y(\theta) = \beta_0 + \textstyle\sum_i \beta_i\theta_i + \sum_i \beta_{ii}\theta_i^2 + \sum_{i<j}\beta_{ij}\theta_i\theta_j .$$
Check the fit error against seed noise. Then solve the constrained problem of §3.3 on the fitted surfaces with the
reserves $\delta_i$. If more than about three parameters remain, or the fit is poor near the constraint boundary,
switch to constrained Bayesian optimisation with noisy expected improvement [17] in batches, but only if the extra
evaluations can change the decision.

### Stage 5. Confirm near the predicted optimum

Measure a handful of points around the surrogate's best feasible point, especially near the binding margin. The
choice is always a **measured** point, never a predicted one.

### Stage 6. Shortlist on fresh seeds; freeze one finalist

Re-run two or three candidates plus the parent and the hand-picked point on **new paired seeds**. This guards against
a winner that was only lucky on the search seeds. Freeze one finalist, preferring margin over a speed difference
smaller than noise.

### Stage 7. Qualification

Run the finalist and the parent on the full evaluation battery (every scenario the deployed robot must pass) on fresh
seeds, and compare them case by case. Rules:
- No new hard events. For rare events, $0$ events in $n$ independent runs still allows an event rate up to about
  $3/n$ at 95 % confidence [43†] ($1 - 0.05^{1/n}$ exactly; 8 % for $n = 36$). Rare-event claims need many runs.
- Totals are not enough: list every case that flips between pass and fail, in both directions.

### Stage 8. Distil and measure retention

- Make sure training actually **visits the gate's context**. A slope rule needs slope tiles with climbing commands
  in the training terrain; a rule that is never active in training cannot be learned.
- Verify the teacher's labels through the training code path (history order, normalisation, mirroring) against the
  evaluator.
- Train, then run Stage 7 again on the student and report the retention $\rho$ for every quantity.

### Stage 9. Iterate

The student becomes the new parent; later rules are increments around it.

### Algorithm 1 (summary)

```
input: parent π0, failure diagnosis, operator family T, box Θ (identity ∈ Θ), panel S, floors δ
1  noise ← run {π0, hand point} on 3 seeds                       # Stage 2
2  traj  ← Campolongo-select r of M random Morris trajectories    # Stage 3
3  for each point θ in traj: run panel S on seed 0 → J, margins, exposure
4  keep  ← parameters with large μ* on J, a binding margin or exposure
5  grid  ← 3^k factorial on keep (others frozen); run on 3 seeds  # Stage 4
6  fit quadratic surfaces; θ* ← argmax Ĵ s.t. m̂_i ≥ δ_i
7  confirm ← measure points near θ*; choose best measured feasible # Stage 5
8  shortlist on fresh seeds (+ π0 + hand point); freeze θ_final    # Stage 6
9  qualify θ_final vs π0 on the full battery, fresh seeds, case by case  # Stage 7
10 if pass: distil π_{θ_final} → π1; qualify π1; report retention  # Stage 8
```

### Typical budget

On a 28-core machine running about 20 evaluator processes, one 10 s slope run takes about 25 s wall time.

| Stage | Settings | Runs | Wall time (ours) |
|---|---|---|---|
| 2. Noise | 2 × 3 seeds | 72 | ~5 min |
| 3. Screen | 56 | 672 | ~25 min |
| 4. Grid | 18 (+2 references) × 3 seeds | 660 | ~15 min |
| 5. Confirm | 6 × 3 seeds | 198 | ~5 min |
| 6. Shortlist | 5 × 3 fresh seeds (+2 obstacle runs each) | 175 | ~5 min |
| 7. Qualify | slope sweep 3 × 24 cells × 3 seeds; battery 2 × 114 × 3 seeds | 216 + 684 | ~25 min |

Searching is cheap; qualification and distillation are the expensive parts. The whole search and qualification fits
in about two hours of machine time.

---

## 5. Case study: slope climbing

### 5.1 Setup

- **Robot:** DHAV-Hy, 22.9 kg, 16 actuators. Wheel radius 0.086 m. Wheel motor torque–speed limit 14 N·m at stall
  to 0 at 45 rad/s. Wheel velocity loop $\tau = 0.5\,(\omega^* - \omega)$; deploy gains are never changed. Team rule:
  wheel speed target at most 40.5–41 rad/s.
- **Parent:** m17a, the submitted policy (100 m in 16.57 s, peak 6.90 m/s on flat).
- **Simulator:** MuJoCo [45†], measured leg-motor curve, braking = motoring curve mirrored, sensor noise as in
  training. Inclines are emulated by tilting gravity; the policy's perceived gravity tilts with it. Validation against
  the external evaluator: an earlier model, s3d, measures 3.41 / 0.93 m/s at command 7 on 15° / 25° in our emulation,
  against 3.53 / 0.80 reported by the organisers.
- **Why it matters:** the organisers' own test is flat ground plus 15° and 25° slopes, scored by peak speed per
  command.

### 5.2 Diagnosis (Stage 0)

At command 7 on 15° the parent's sustained speed is 2.26 m/s, the same at commands 4–7. The physics:

| Quantity | Value |
|---|---|
| Gravity component along the slope | $22.9 \times 9.81 \times \sin 15° \approx 58$ N, 1.25 N·m per wheel |
| Rolling drag in the simulator at ~3 m/s (flat) | about 1.8–2.0 N·m per wheel |
| Measured wheel torque | 3.05 N·m (77 % of the motor curve, not saturated) |
| Wheel speed target (policy) | ~38.6 rad/s (at the team cap) |
| Wheel lag at gain 0.5 | $3.05 / 0.5 \approx 6.1$ rad/s, so the wheel turns at ~32.5 rad/s |
| Rim speed | $32.5 \times 0.086 = 2.80$ m/s |
| Body speed | 2.26 m/s (remainder: slip, not fully resolved) |
| Thigh joint rate | 0.07 rad/s (legs still) |

So the parent rolls on wheels alone, and rolling is capped by the wheel speed limit. Even an uncapped target cannot
exceed ~35 rad/s at 3.05 N·m on the motor curve. Every model from m5 onward behaves like this (15° at 2.1–2.5 m/s,
thigh rate below 0.35). Older models that stride uphill (thigh rate 1.6–2.0) reach 3.3–3.5 m/s. Training since its
fourth phase contains no slope tiles.

**Hypothesis:** the parent's striding gait is keyed to its own speed estimate, which never reaches the switch-over
speed uphill. **Test without training:** add +1 to +5 m/s to the estimate uphill. At +2 the legs start to stride
(thigh rate 2.7 rad/s) and 15° rises from 2.29 to 3.80 m/s; at +4 it reaches 4.46 m/s.

### 5.3 Operator and box (Stage 1)

**Perception steering of the speed estimate.** The forward component of $\hat v$ becomes
$\hat v_x + b \cdot \gamma$, with
$\gamma = \operatorname{ramp}(\sin\alpha;\, s_0, w_s) \cdot \operatorname{ramp}(v_x^*;\, c_0, w_c)$,
where $\sin\alpha$ is the nose-up incline read from projected gravity. A routing share $w_m$ takes the wheel actions
partly from the unsteered pass.

| Parameter | Meaning | Box | Hand-picked |
|---|---|---|---|
| $b$ | bias added to the speed estimate (m/s) | 1 – 5 | 4 |
| $s_0$ | incline ramp start, $\sin\alpha$ | 0.05 – 0.20 (2.9° – 11.5°) | 0.10 (5.7°) |
| $w_s$ | incline ramp width | 0.05 – 0.25 | 0.10 (full at 11.5°) |
| $c_0$ | command ramp start (m/s) | 1.5 – 4.5 | 2.5 |
| $w_c$ | command ramp width (m/s) | 0.5 – 2.0 | 1.0 |
| $w_m$ | wheel actions from the unsteered pass | 0 – 1 | 0 |

**Panel:** 15° and 25° at commands 3, 5, 7 (objective cells); 8° and 11° at commands 5, 7 (ramp probes); later also
15° at command 3.5 (inside the command ramp); two 100 m obstacle runs (off-target exposure).
**Objective** $J$: mean forward speed over the last 5 s of each 10 s objective run, averaged over the six cells.
**Margins:** smallest body-to-body clearance over all runs (floor 38 mm, preferred reserve 43 mm); wheel speed
target; wheel torque clipping share; lowest base height.
**Hard events:** fall, self-contact.

### 5.4 Noise (Stage 2)

| | Parent | Hand-picked |
|---|---|---|
| $J$ on seeds 0 / 1 / 2 | 1.856 / 1.849 / 1.856 (sd 0.004) | 2.654 / 2.690 / 2.711 (sd 0.029) |
| Worst clearance per seed | 60 / 60 / 62 mm | **38.4 / 33 / 36 mm** |

The objective is very repeatable, so one seed per setting suffices for screening. Clearance is not: the hand-picked
value already fails the floor on two of three seeds.

### 5.5 Screening (Stage 3)

Eight Campolongo-selected trajectories of 7 points = 56 settings, one seed each.

| Parameter | $J$: $\mu^*$ ($\sigma$) | 15°: $\mu^*$ | 25°: $\mu^*$ ($\sigma$) | Clearance $\mu^*$ (mm) | Reading |
|---|---|---|---|---|---|
| $s_0$ | **0.51** (0.42) | 0.89 | 0.16 | **16.8** | earlier start: faster, closer bodies, more obstacle exposure |
| $b$ | **0.35** (0.43) | 0.51 | **0.49** (0.68) | **16.9** | helps 15°; on 25° the sign depends on other knobs |
| $w_s$ | 0.21 (0.31) | 0.27 | 0.15 | **13.5** | gentle fade keeps clearance |
| $w_m$ | 0.17 (0.30) | 0.06 | 0.28 | 5.8 | wheels following the rule are needed on 25° |
| $c_0$ | 0.16 (0.31) | 0.16 | 0.16 | 0.1 | minor |
| $w_c$ | 0.11 (0.26) | 0.11 | 0.10 | 0.0 | minor |

Effects are per full range of each parameter. Off-target exposure (share of time the gate is on during the obstacle
runs) fell from 12.6 % at $s_0 = 0.05$ to 3.8 % at 0.10, 1.0 % at 0.15 and 0.6 % at 0.20.

**Decisions:**
- freeze the command ramp ($c_0 = 3.0$, $w_c = 1.0$: off below command 3, full from 4);
- fix $s_0 = 0.10$ as a compromise between speed and obstacle exposure;
- carry $b$, the ramp end $s_1 = s_0 + w_s$, and $w_m$ into the grid.

No screened point beat the hand-picked $J$ while keeping 38 mm.

### 5.6 Local design (Stage 4)

Grid $b \in \{3, 4, 5\} \times s_1 \in \{0.20, 0.275, 0.35\} \times w_m \in \{0, 0.5\}$, seeds 0–2, with both references
on the same seeds. Selected rows:

| Setting | $J$ | 15° | 25° | Worst clearance | Self-contact |
|---|---|---|---|---|---|
| Parent | 1.85 | 2.24 | 1.46 | 60.1 mm | 0 |
| Hand-picked ($b$ 4, $s_1$ 0.20, $c_0$ 2.5) | 2.68 | 3.40 | 1.97 | 32.7 mm | 0 |
| $b$ 5, $s_1$ 0.20, $w_m$ 0 | 2.88 | 3.26 | 2.49 | 24.1 mm | 1 |
| $b$ 4, $s_1$ 0.275, $w_m$ 0 | 2.56 | 3.25 | 1.86 | 39.8 mm | 0 |
| $b$ 3, $s_1$ 0.20, $w_m$ 0 | 2.46 | 3.33 | 1.59 | 43.1 mm | 0 |
| $b$ 4, $s_1$ 0.275, $w_m$ 0.5 | 2.43 | 3.20 | 1.66 | 45.0 mm | 0 |
| $b$ 3, $s_1$ 0.35, $w_m$ 0.5 | 2.03 | 2.54 | 1.51 | 59.5 mm | 0 |

Speed and clearance lie on one frontier: about 2.88 at 24 mm, 2.68 at 33 mm, 2.56 at 40 mm, 2.46 at 43 mm. The
hand-picked point is on the frontier, on the infeasible side. Quadratic fits over the 18 points have RMS errors of
0.017 m/s ($J$), 2.0 mm (worst clearance) and 0.030 m/s (25° speed), comparable to seed noise.

### 5.7 Confirmation (Stage 5)

| Point | Predicted $J$ / clearance | Measured (3 seeds) |
|---|---|---|
| $b$ 3.7, $s_1$ 0.26, $w_m$ 0 (surrogate optimum at ≥ 43 mm) | 2.516 / 43.2 mm | **2.51 / 43.0 mm** |
| $b$ 3.5, $s_1$ 0.24, $w_m$ 0 | 2.509 / 43.5 mm | **2.50 / 45.3 mm** |
| $b$ 4.0, $s_1$ 0.29, $w_m$ 0 | | 2.52 / 40.8 mm |
| $b$ 4.5, $s_1$ 0.33, $w_m$ 0.25 | | 2.50 / 39.1 mm |

### 5.8 Shortlist on fresh seeds (Stage 6)

Seeds 3–5:

| | $J$ | Worst clearance | Wheel clipping share |
|---|---|---|---|
| Parent | 1.86 | 60.2 mm | 0.25 |
| Hand-picked | 2.71 | **34.2 mm** | 0.57 |
| **A** ($b$ 3.5, $s_1$ 0.24, $w_m$ 0) | **2.53** | **45.4 mm** | 0.49 |
| B ($b$ 3.7, $s_1$ 0.26, $w_m$ 0) | 2.54 | 43.9 mm | 0.50 |
| C ($b$ 5, $s_1$ 0.35, $w_m$ 0.5) | 2.46 | 39.1 mm | 0.35 |

**Finalist A** was frozen: the same speed as B within 0.01 m/s, with more clearance reserve.

### 5.9 Qualification (Stage 7)

**Slope sweep, fresh seeds 6–8** (peak forward speed at commands 5 / 6 / 7; mean of three seeds):

| | 15° | 25° | Worst clearance, forward-command slope runs |
|---|---|---|---|
| Parent | 2.33 / 2.25 / 2.28 | 1.45 / 1.48 / 1.55 | 60 mm |
| Hand-picked | 3.74 / 4.34 / 4.52 | 1.95 / 3.32 / 3.49 | **31.4 mm** |
| **A** | **3.72 / 4.08 / 4.18** | **1.70 / 1.85 / 2.81** | **41.1 mm** |

No falls or self-contacts on any slope run. Commands 1–3, reverse, sideways and turning in place are identical to the
parent, because the command gate is closed there. One parent behaviour, unaffected by the rule, showed up: turning in
place on 25° brought the two rear wheels to 0 mm on one of three seeds, which the evaluator does not count as a
self-contact.

**Full battery, noise seeds 0–2** (114 cases each: dash, control, payload, pushes, obstacles, friction,
sim-to-real, stacked hazards):

| | Seed 0 | Seed 1 | Seed 2 | Total |
|---|---|---|---|---|
| Parent | 96 | 93 | 91 | 280 / 342 |
| A | 94 | 93 | 91 | 278 / 342 |

Comparing case by case, 14 cases flip:
- A passes 6 that the parent fails and fails 8 that the parent passes.
- Obstacles: the parent passes 53/54 and A 50/54. A loses three "mixed" runs and one 10 cm block run (stuck), and
  gains one "mixed" run.
- The rest is in push recovery at top speed, friction and stacked cases, which flip in both directions.

The flat-ground and payload groups are identical, as the incline gate predicts. The obstacle loss is not yet
separable from chaotic run-to-run divergence (4 losses against 1 gain; one-sided sign test $p \approx 0.19$). It is
consistent with the gate opening briefly when the nose lifts over a block edge.

**Open qualification issue.** Before distillation, the incline gate should ignore short nose-up transients. Two
options:
- require the incline over the whole 6-frame history;
- start the ramp later ($s_0 = 0.15$ cut exposure from 3.8 % to 1.0 % in the screen).

The obstacle group must then be re-run on more seeds. The wheel speed target also needs a clamp at 41 rad/s inside the
gate: A's worst-run 99th percentile was 41.8 against the parent's 41.5.

*Note (revised): every slope speed in §5.3–5.9 is the robot's forward speed in its own frame. On 15° it is close to
the real uphill speed; on 25° it is not, and the 25° conclusions of those sections are withdrawn. §5.11 gives the
corrected numbers.*

### 5.10 Distillation (Stage 8): first attempt

Training gained an option for slope tiles: an inverted-pyramid column (12 % of robots; the robot starts on a flat
floor and every direction leads uphill) whose cohort rows get straight climbing commands of 3–7 m/s. The terrain
levels restored from the parent survived the extra column (4 → 5 columns, levels kept). The first student, m18s,
trained 310 updates from the parent with teacher A on every row (about 32 minutes). Two observations:
- the terrain curriculum moved the slope robots to gentler tiles over the run (mean level 10.0 → 7.8, about 12°), so
  steep slopes became rare;
- with a heading hold the student climbed 25° faster than its teacher (2.27–2.33 vs 1.91 m/s), but without one it
  copied and amplified the teacher's turn-off (§5.11), and its 25° clearance (30–36 mm) failed the floor.

m18s was not accepted. The second student is described at the end of §5.11.

---

### 5.11 A wrong objective, and how it was caught

**What happened.** The first student (m18s, teacher = finalist A) looked strong on the panel: 25° at command 7 rose
to a peak of 4.86 m/s. A viewer run showed the robot turning across the slope. Re-scoring in the task frame (world
+x speed = straight up the incline, mean over 5–9 s after the command) gave, at command 7 on fresh seeds:

| | m17a | Hand-picked | A | m18s |
|---|---|---|---|---|
| 15°, no heading hold | 2.25 (drift 11°) | 3.86–4.30 | 3.91 (24°) | 3.35–3.52 (38–42°) |
| 25°, no heading hold | 1.53 (2°) | −0.19 to 1.10 (96–126°) | 1.16 (80°) | −1.10 to −0.85 (134–136°) |
| 25°, with heading hold | 1.53 | | 1.91 | 2.27–2.33 |

The panel had scored body-frame forward speed, every run started aligned with the fall line, and heading was not a
margin. The search therefore preferred settings whose stride climbed fast while pointed uphill and turned away
otherwise. On real flat ground all models hold their heading within 2.5° in 10 s; the problem is specific to the
striding gait on steep inclines.

**Diagnosis with the corrected panel** (±5° start headings, no hold, 25°, command 7):
- the parent stays straight (1.53 m/s, ≤3° drift); teacher A turns 140° and goes downhill (−2.0 m/s);
- forcing equal left and right wheel targets makes it worse (0.81 m/s, 101°): the wheels were not the cause;
- wheel-differential counter-steering of up to 6 rad/s has no effect: in the stride the wheels lack yaw authority;
- the turn grows with positive feedback (yaw rate 0.08 → 0.43 rad/s, lateral slip 0.9 m/s, roll 10°): the striding
  gait is yaw-unstable on a steep incline, and the blind policy has no heading signal, only yaw rate.

**Fix, found with the same machinery in about an hour:** fade the bias to zero at 25° (the robot rolls there) and
counter-steer through the policy's own yaw control (shown yaw command −2 × measured yaw-rate error):

| Command 7, no hold, fresh seeds | m17a | Fixed teacher |
|---|---|---|
| 25°, aligned start | 1.53 (2°) | 1.66 (4°) |
| 25°, ±5° start | 1.53 (3°) | 1.63–1.65 (7–9°) |
| 15°, aligned start | 2.25 (11°) | 3.62 (16°) |
| 15°, ±5° start | 2.09 (22–24°) | 3.26 (41–46°) |
| 11°, aligned start | 2.93 | 4.16 (9°) |

25° now passes its heading gate; 15° is 1.4 m/s faster than the parent but still drifts from a perturbed start. No
rule on top of the parent removed that, so the remaining correction is left to training: the next student (m18t)
trains on 14–25° slopes at every curriculum level, with a cost on heading error during straight climbs, using the
fixed teacher. Its result will be reported here.

**What this says about the method.** The search machinery (screening, response surface, fresh-seed checks) did what
it was asked; the objective and panel of Stage 1 asked the wrong question. The checklist added to Stage 1 (task-frame
score, perturbation probes, every degradable behaviour as a margin, an early look at the behaviour) is the lesson.

---

## 6. Negative results

**Top-speed push recovery.** The parent failed 23 of 54 top-speed push cases, against 6 for an older model.
- *Diagnosis:* the evaluator's recovery tolerance is 1.5× the speed error before the push, so a faster robot is judged
  more strictly. Rescored with the older model's tolerance, the parent recovers 27/27 single pushes. The remaining
  real loss comes from the driver's line correction after the push: with heading-only correction, side pushes fail
  1/6 instead of 6/6.
- *Screen:* four operators were screened on 18 push events: a small-yaw command gain, the sprint stride kept under
  yaw, both together, and a yaw clip. None reached the gate. The yaw clip kept speed but doubled the lateral excursion
  and conflicted with a project rule (yaw over speed at high commanded speed).
- *Outcome:* no training was spent.

**A mature sprint rule.** On an earlier parent, three settings adjacent to the hand-tuned sprint teacher moved the
peak by only +0.015 to +0.035 m/s, and one lost 0.07 s at 20 ms delay. The response surface around mature rules is
flat. SSD's value there is to *establish* that cheaply, not to promise gains.

---

## 7. Discussion

### 7.1 What is new, and what is not

Individually, every ingredient is published:
- rule- or controller-parameter tuning from rollouts [5–11];
- constrained optimisation [15–19];
- designed experiments and screening [1–4];
- searching a low-dimensional input of a frozen policy [37–39];
- distillation with on-policy labels [26–28];
- improve-then-imitate loops [31–33].

What we have not found is their combination, and in particular:
1. **Perception steering as a teacher.** Shifting the channels a trained policy already reads, including its own
   internal speed estimate, triggers latent behaviours (a gait switch) in new contexts with no training and no added
   latent input.
2. **Teacher construction as a constrained, designed experiment,** with worst-case margins, off-target exposure as an
   explicit output, and fresh-seed qualification before any training is spent.
3. **Distillation with measured retention,** closing a loop in which every generation's rule is an increment around
   an exact identity.

The honest claim is "the best validated setting in the tested box", not a global optimum. The rule's *structure* is
still chosen by a person (Stage 0).

### 7.2 Why designed experiments rather than a black-box optimiser alone

- **Few, cheap, structured parameters.** Six parameters and 30-s runs suit a screen plus a small grid. The grid's
  surfaces fit to seed-noise level, so an adaptive optimiser has little left to find.
- **Explanation.** $\mu^*$, $\sigma$ and the response surfaces show which knob controls which trade-off. That
  diagnosis is what a reader needs, and what guides the next rule.
- **Rare events are not smooth.** Self-contacts and obstacle failures are audited directly over many runs, not
  modelled by a surrogate.

Constrained Bayesian optimisation [17, 18] remains the next step when more than about three parameters stay active
or the surfaces fit poorly near the constraint.

### 7.3 Limitations and threats to validity

- **Simulation only.** No hardware validation. Slope emulation by tilted gravity is not a real ramp: no transition
  edge, and constant tilt.
- **Single parent, single rule** in the full case study; two negative results.
- **Chaotic long runs.** 100 m runs diverge across machines and seeds; pass/fail on single obstacle runs is noise,
  so qualification needs many seeds.
- **Scoring window.** The objective used a fixed window that starts 1 s after the evaluator's settle phase. It was
  identical for all settings, so rankings are unaffected, but absolute values differ slightly from a
  command-aligned window.
- **Objective mistakes propagate silently.** The first slope objective was measured in the body frame and the panel
  had no perturbed starts; the 25° part of the search optimised the wrong quantity until a viewer run exposed it
  (§5.11). The Stage 1 checklist addresses this, but only for failure modes someone thinks to probe.
- **Distillation:** the first student (m18s) amplified the teacher's instability; the second (m18t) is in training.
- **Structure discovery is manual.** A searchable library of input-channel shifts could make part of it automatic
  (§7.4), but cannot express routing or new gating logic.

### 7.4 How to generalise

SSD applies to any frozen policy whose input includes interpretable channels: commands, estimates, perceived state.

| Step | General recipe |
|---|---|
| Diagnose | Find a context where the policy under-performs; check whether a behaviour that would help exists elsewhere in its operating range (here: striding at higher speed). |
| Choose a channel | Prefer input steering on channels the policy uses to select behaviour (commands, estimates); use output shaping for magnitude changes. |
| Gate | One ramp per context signal (start + width); multiply; always include an off-target probe. |
| Box | Amplitudes from 0 to about the value that first produces the behaviour; gate starts across the plausible context range. |
| Screen | $r = 8$–$10$ Morris trajectories, $r(d+1)$ settings, one seed if the objective's seed sd is small. |
| Grid | $3^k$ on $k \le 3$ active factors, 3 seeds, quadratic fits; otherwise constrained BO. |
| Decide | Measured point, worst-case margins with reserve, fresh-seed shortlist, case-by-case qualification. |
| Distil | Make sure training visits the context; check label parity; report retention. |

Candidates beyond locomotion include manipulation policies with commanded goals or estimated object states, and
driving policies with speed or curvature commands.

---

## 8. Conclusion

Hand-tuned rule teachers are effective but unsystematic. SSD makes them a small constrained design problem. In the
slope case it replaced a hand-picked value that violated a clearance floor on every seed set with a measured setting
that meets every margin and raises the 15° climbing speed by about 1.5 m/s. The fitted surface predicted that setting
accurately, and the procedure documented which knobs matter and why. Its first objective was wrong for the steep slope
(body-frame speed, no perturbed starts, no heading margin); the corrected panel exposed and fixed the resulting
turn-off within an hour, and the lesson is now part of the method's first stage. Where tuning cannot pay, as with
mature sprint rules and push recovery, the same discipline says so within an hour. Remaining work: the second student
(m18t) and its retention, the 15° heading drift from perturbed starts, and hardware.

---

## Appendix A. Notation and formulas

| Symbol | Meaning |
|---|---|
| $\pi_0, \pi_\theta, \pi_1$ | parent, teacher (steered parent), student |
| $\gamma(o)$ | gate, product of ramps $\operatorname{clip}((x-s)/w, 0, 1)$ |
| $J(\theta)$ | objective: mean sustained speed over the objective cells |
| $m_i$ | margins, worst run; $\delta_i$ reserves |
| $EE_i, \mu_i^*, \sigma_i$ | elementary effect, mean absolute effect, spread |
| $\Delta$ | Morris step, $p/(2(p-1))$ |
| $\rho_y$ | retention of quantity $y$ |

Rule of three: zero events in $n$ independent trials gives a 95 % upper bound on the event probability of
$1 - 0.05^{1/n} \approx 3/n$.

## Appendix B. Reproducibility (project files)

| Item | Location |
|---|---|
| Operator (perception steering, routing) | `collab/slopes_m17/vbias.py` |
| Panel and scoring | `collab/slopes_m17/opt/panel.py` |
| Morris design, run, report | `collab/slopes_m17/opt/morris.py`, `morris_design.json`, `mars_morris_report.txt` |
| Grid, confirmation, shortlist | `collab/slopes_m17/opt/grid.py`, `follow.py`, `shortlist.py`, `mars_*_report.txt` |
| Slope qualification | `collab/slopes_m17/opt/qualify_slopes.py`, `mars_qual_slopes_report.txt` |
| Battery qualification | `collab/slopes_m17/mars/qualify_battery.sh`, `opt/summary_q_*.csv`, `mars_qual_battery.txt` |
| Slope emulation (evaluator patch) | `collab/slopes_m17/mars/eval_scenario_mars_slope.py` |
| Design discussion | `collab/213_*`, `214_*`, `215_conclusion_teacher_optimisation.md`, `216_*`, `217_*` |
| Verified reading list | `collab/213_literature.md` |

---

## References

[1] M. D. Morris. Factorial sampling plans for preliminary computational experiments. *Technometrics* 33(2):161–174,
1991. https://www.stat.cmu.edu/technometrics/90-00/vol-33-02/v3302161.pdf

[2] F. Campolongo, J. Cariboni, A. Saltelli. An effective screening design for sensitivity analysis of large models.
*Environmental Modelling & Software* 22(10):1509–1518, 2007. https://doi.org/10.1016/j.envsoft.2006.10.004

[3] A. Saltelli, P. Annoni, I. Azzini, F. Campolongo, M. Ratto, S. Tarantola. Variance based sensitivity analysis of
model output. Design and estimator for the total sensitivity index. *Computer Physics Communications*
181(2):259–270, 2010. https://doi.org/10.1016/j.cpc.2009.09.018

[4]† G. E. P. Box, K. B. Wilson. On the experimental attainment of optimum conditions. *Journal of the Royal
Statistical Society, Series B* 13(1):1–45, 1951. https://doi.org/10.1111/j.2517-6161.1951.tb00067.x

[5] N. Kohl, P. Stone. Policy gradient reinforcement learning for fast quadrupedal locomotion. *IEEE ICRA*, 2004.
https://www.cs.utexas.edu/~AustinVilla/details/papers/icra04.pdf

[6] D. Lizotte, T. Wang, M. Bowling, D. Schuurmans. Automatic gait optimization with Gaussian process regression.
*IJCAI*, pp. 944–948, 2007. https://www.ijcai.org/Proceedings/07/Papers/152.pdf

[7] R. Calandra, A. Seyfarth, J. Peters, M. P. Deisenroth. Bayesian optimization for learning gaits under
uncertainty. *Annals of Mathematics and Artificial Intelligence* 76(1–2):5–23, 2016.
https://doi.org/10.1007/s10472-015-9463-9

[8] M. Tesch, J. Schneider, H. Choset. Using response surfaces and expected improvement to optimize snake robot gait
parameters. *IEEE/RSJ IROS*, 2011. https://doi.org/10.1109/IROS.2011.6095076

[9] C. Gehring, S. Coros, M. Hutter, C. D. Bellicoso, H. Heijnen, R. Diethelm, M. Bloesch, P. Fankhauser,
J. Hwangbo, M. Hoepflinger, R. Siegwart. Practice makes perfect: an optimization-based approach to controlling agile
motions for a quadruped robot. *IEEE Robotics & Automation Magazine* 23(1):34–43, 2016.
https://doi.org/10.1109/MRA.2015.2505910

[10] D. Widmer, D. Kang, B. Sukhija, J. Hübotter, A. Krause, S. Coros. Tuning legged locomotion controllers via
safe Bayesian optimization. *CoRL*, 2023. https://arxiv.org/abs/2306.07092

[11] A. Rai, R. Antonova, S. Song, W. Martin, H. Geyer, C. Atkeson. Bayesian optimization using domain knowledge on
the ATRIAS biped. *IEEE ICRA*, 2018. https://arxiv.org/abs/1709.06047

[12] F. Berkenkamp, A. P. Schoellig, A. Krause. Safe controller optimization for quadrotors with Gaussian
processes. *IEEE ICRA*, 2016. https://arxiv.org/abs/1509.01066

[13] F. Berkenkamp, A. Krause, A. P. Schoellig. Bayesian optimization with safety constraints: safe and automatic
parameter tuning in robotics. *Machine Learning* 112(10):3713–3747, 2023. https://arxiv.org/abs/1602.04450

[14] Y. Sui, V. Zhuang, J. Burdick, Y. Yue. Stagewise safe Bayesian optimization with Gaussian processes. *ICML*,
2018. https://arxiv.org/abs/1806.07555

[15] J. R. Gardner, M. J. Kusner, Z. Xu, K. Q. Weinberger, J. P. Cunningham. Bayesian optimization with inequality
constraints. *ICML*, PMLR 32(2):937–945, 2014. https://proceedings.mlr.press/v32/gardner14.html

[16] M. A. Gelbart, J. Snoek, R. P. Adams. Bayesian optimization with unknown constraints. *UAI*, 2014.
https://arxiv.org/abs/1403.5607

[17] B. Letham, B. Karrer, G. Ottoni, E. Bakshy. Constrained Bayesian optimization with noisy experiments.
*Bayesian Analysis* 14(2):495–519, 2019. https://arxiv.org/abs/1706.07094

[18] D. Eriksson, M. Poloczek. Scalable constrained Bayesian optimization. *AISTATS*, 2021.
https://arxiv.org/abs/2002.08526

[19] D. Eriksson, M. Pearce, J. Gardner, R. D. Turner, M. Poloczek. Scalable global optimization via local
Bayesian optimization. *NeurIPS*, 2019. https://arxiv.org/abs/1910.01739

[20] M. Balandat, B. Karrer, D. R. Jiang, S. Daulton, B. Letham, A. G. Wilson, E. Bakshy. BoTorch: a framework for
efficient Monte-Carlo Bayesian optimization. *NeurIPS*, 2020. https://arxiv.org/abs/1910.06403

[21] N. Hansen, A. Ostermeier. Completely derandomized self-adaptation in evolution strategies. *Evolutionary
Computation* 9(2):159–195, 2001. https://doi.org/10.1162/106365601750190398

[22] A. Y. Ng, M. I. Jordan. PEGASUS: a policy search method for large MDPs and POMDPs. *UAI*, 2000.
https://arxiv.org/abs/1301.3878

[23]† M. Pearce, M. Poloczek, J. Branke. Bayesian optimization allowing for common random numbers. *Operations
Research*, 2022. https://arxiv.org/abs/1910.09259

[24] V. Heidrich-Meisner, C. Igel. Hoeffding and Bernstein races for selecting policies in evolutionary direct
policy search. *ICML*, pp. 401–408, 2009. https://doi.org/10.1145/1553374.1553426

[25] K. Jamieson, A. Talwalkar. Non-stochastic best arm identification and hyperparameter optimization. *AISTATS*,
PMLR 51:240–248, 2016. https://proceedings.mlr.press/v51/jamieson16.html

[26] S. Ross, G. Gordon, J. A. Bagnell. A reduction of imitation learning and structured prediction to no-regret
online learning. *AISTATS*, 2011. https://arxiv.org/abs/1011.0686

[27] A. A. Rusu et al. Policy distillation. arXiv:1511.06295, 2015. https://arxiv.org/abs/1511.06295

[28] S. Schmitt et al. Kickstarting deep reinforcement learning. arXiv:1803.03835, 2018.
https://arxiv.org/abs/1803.03835

[29] D. Chen, B. Zhou, V. Koltun, P. Krähenbühl. Learning by cheating. *CoRL*, 2019.
https://arxiv.org/abs/1912.12294

[30] J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter. Learning quadrupedal locomotion over challenging
terrain. *Science Robotics* 5(47):eabc5986, 2020. https://arxiv.org/abs/2010.11251

[31] T. Anthony, Z. Tian, D. Barber. Thinking fast and slow with deep learning and tree search. *NeurIPS*, 2017.
https://arxiv.org/abs/1705.08439

[32] D. Silver et al. Mastering the game of Go without human knowledge. *Nature* 550:354–359, 2017.
https://doi.org/10.1038/nature24270

[33] S. Levine, V. Koltun. Guided policy search. *ICML*, PMLR 28, 2013.
https://proceedings.mlr.press/v28/levine13.html

[34] T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling. Residual policy learning. arXiv:1812.06298, 2018.
https://arxiv.org/abs/1812.06298

[35] T. Johannink et al. Residual reinforcement learning for robot control. arXiv:1812.03201, 2018.
https://arxiv.org/abs/1812.03201

[36] A. Iscen, K. Caluwaerts, J. Tan, T. Zhang, E. Coumans, V. Sindhwani, V. Vanhoucke. Policies modulating
trajectory generators. *CoRL*, PMLR 87:916–926, 2018. https://arxiv.org/abs/1910.02812

[37] W. Yu, C. K. Liu, G. Turk. Policy transfer with strategy optimization. *ICLR*, 2019.
https://arxiv.org/abs/1810.05751

[38] W. Yu, J. Tan, Y. Bai, E. Coumans, S. Ha. Learning fast adaptation with meta strategy optimization. *IEEE
Robotics and Automation Letters*, 2020. https://arxiv.org/abs/1909.12995

[39] W. Yu, V. C. V. Kumar, G. Turk, C. K. Liu. Sim-to-real transfer for biped locomotion. *IEEE/RSJ IROS*, 2019.
https://arxiv.org/abs/1903.01390

[40] A. Kumar, Z. Fu, D. Pathak, J. Malik. RMA: rapid motor adaptation for legged robots. *RSS*, 2021.
https://arxiv.org/abs/2107.04034

[41] A. Cully, J. Clune, D. Tarapore, J.-B. Mouret. Robots that can adapt like animals. *Nature* 521:503–507, 2015.
https://arxiv.org/abs/1407.3501

[42] A. Raffin et al. Learning to exploit elastic actuators for quadruped locomotion. arXiv:2209.07171, 2022.
https://arxiv.org/abs/2209.07171

[43]† J. A. Hanley, A. Lippman-Hand. If nothing goes wrong, is everything all right? Interpreting zero numerators.
*JAMA* 249(13):1743–1745, 1983.

[44]† J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. Proximal policy optimization algorithms.
arXiv:1707.06347, 2017. https://arxiv.org/abs/1707.06347

[45]† E. Todorov, T. Erez, Y. Tassa. MuJoCo: a physics engine for model-based control. *IEEE/RSJ IROS*, 2012.
