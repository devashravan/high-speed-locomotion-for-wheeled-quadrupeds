# Fixing a trained policy with a teacher: the two approaches we used

Written 28 Nov 2026. Both approaches change the behaviour of an already trained policy without retraining it from
rewards. Both start the same way (build a teacher and test it in the evaluator) and differ in how the student is
trained to copy it.

Numbers in this file are from our own result files (`D:\inter iit\collab\NIGHT_LOG_28NOV.md` and the notes of 25-26
Nov). The paper references are at the end, with a note on what was checked.

## Why a teacher and not a reward

On this robot, reward penalties for posture or tracking kept failing in the same two ways:

- the policy traded the penalty against speed, or
- the penalty was cancelled by other terms that hold the policy to its old behaviour.

A teacher gives an exact target for all 16 outputs in every situation, and it can be tested in the evaluator before
any training time is spent.

## The shared first part: building the teacher

### What a wrapper is

A wrapper is a small fixed piece of code placed around the trained network.

1. It receives the same 360 observation values as the network.
2. It calls the network and gets its 16 outputs.
3. It edits those outputs before they go to the motors.

Nothing in it is learned. The edits we used:

| Edit | Example |
|---|---|
| Fixed joint offset | front knees 0.18 rad more bent, hips 0.02 rad outward |
| Feedback from the observation | the more the nose is up (read from the gravity values), the more the rear legs extend, with a tight cap |
| Limit on an output | wheel drive faded to zero between 38.8 and 39.8 rad/s |
| Changed input | the network is fed a corrected command instead of the real one (run W2A) |
| Gate | everything fades in between commands 5 and 6, so lower speeds are untouched |

The code is `collab/tools/pwrap.py` (posture) and `collab/tools/gov95.py` (motor limits).

### Search, then gate

1. Try many wrapper settings in the evaluator: 12-seed dashes, posture table, limit shares. One batch of six takes
   about four minutes.
2. Take the setting that meets the targets and run the full check on it: battery on three seeds, obstacle courses on
   six seeds, sprint turn, posture at several commands.
3. Only a wrapped policy that passes becomes the **teacher**.

Lesson from 28 Nov: the first sprint-posture teacher passed every flat test and then failed the battery (81 / 77 / 82
against 86 / 87 / 83), because its pitch feedback was uncapped and threw the robot on 10 cm bars. With the cap it
cleared 102 of 108 obstacle runs. Always run the full battery on the teacher before training.

## Approach A: hand-over (the teacher drives first)

Used for run **W2A** (25 Nov, speed tracking) and run **YS3** (26 Nov, turning on the spot by stepping).

### How it works

1. The teacher drives the robot in simulation. The student only watches and is trained to give the same outputs.
2. Control is handed over in stages. In W2A the share of steps driven by the teacher went 100 % -> 50 % -> 25 % ->
   0 % over 75 updates.
3. In the last stage the student drives every step. The teacher no longer touches the robot; it only answers "what
   would I have done here?", and that answer is the training target.

### Why the hand-over

A student that only ever watched the teacher drive fails the first time it makes a small mistake of its own, because
the teacher never visited that situation. Letting the student drive more and more, while the teacher keeps
labelling, teaches it to recover from its own errors.

### Settings we used

| | W2A | YS3 |
|---|---|---|
| Teacher | the frozen policy itself, fed a calibrated command | a scripted stepping gait riding on the policy |
| Reward training alongside | none (pure copying) | not re-checked for this note (class `StepTurnBCPPO`) |
| Learning rate | 3e-5, actor network only | see `ys_run.sh` |
| Result | tracks within 5 % from standing and ramped | yaw 92-95 %, all legs stepping at yaw +-1 |

### What to watch

- In YS3 the teacher's stepping rhythm had to be synchronised to the student's own gait. Without that the student
  lost the stepping as soon as it took over.
- Use this approach when the teacher does something the student cannot do at all yet.

## Approach B: the student drives from the start

Used for runs **e2 to e6** (27-28 Nov, motor limits) and run **p1** (28 Nov, sprint posture).

### How it works

1. The student starts as a copy of the current policy and drives the robot from the first update.
2. At every step the teacher is asked what it would have done in that exact situation. That is the target for the
   student's 16 outputs.
3. The target is blended in from the old behaviour over the first 30 updates, so the network does not jump.
4. Situations the teacher does not change (lower speeds, standing) use the old policy as the target. This keeps old
   skills.
5. The normal PPO reward training keeps running alongside the copying.

### Why no hand-over is needed

The teacher is the student's own network with a small correction on top. On the first update the student already
drives almost exactly like the teacher, so there is nothing to protect it from.

### Settings of run p1

| Setting | Value |
|---|---|
| Start and "old policy" target | e6 at checkpoint 2000 |
| Rows labelled by the teacher | every row commanded above 5 m/s, on all terrains |
| Weights of the copying targets | sprint and standing 1.0, turning 0.2, the rest 0.01 |
| Weight of copying against PPO | 100 |
| Learning rate | 2e-5 |
| Length | 10 warm-up updates with the actor frozen, then 150 |
| Blend-in of the teacher target | 30 updates |

### Result of run p1 (checkpoint 2080, against e6)

| | e6 | p1 at 2080 |
|---|---|---|
| Mean peak, 12 seeds, no delay | 6.033 m/s | 6.046 m/s |
| Sprint trunk | 6.2 deg nose-up | 1.8 deg nose-up |
| Tracks front / rear | 344 / 326 mm | 381 / 368 mm |
| Same-side wheel spacing, median / tightest | 362 / 273 mm | 379 / 294 mm |
| Battery of 93, three seeds | 86 / 87 / 83 | 86 / 86 / 86 |

### What to watch

- Do not use a hidden flag such as "flat ground" to decide which rows get the teacher's target. The student cannot
  see the flag, so the same observation gets two different targets. That is how e6 lost obstacle cases. In p1 the
  teacher's target depends only on what the student observes.
- The student can end slightly worse than its teacher on rough ground (p1: closest wheel distance on obstacles
  169.8 mm, teacher 175.1 mm), so the student needs the same full check as the teacher.

## Side by side

| | A: hand-over | B: student drives |
|---|---|---|
| Who drives at the start | teacher | student |
| Who drives at the end | student | student |
| Hand-over schedule | 100 % -> 0 % teacher | none; target blended in |
| Reward training alongside | no in W2A | yes |
| Old skills protected by | nothing extra | old-policy targets on untouched rows |
| Use when | the teacher does something new for the student | the teacher is a small correction of the student |
| Our runs | W2A, YS3 | e2-e6, p1 |

## Is this from a paper?

Not from a single paper, and we do not claim it is new. The parts are standard.

| Part of our method | Closest paper |
|---|---|
| Student drives, teacher relabels; staged mixing of teacher and student control (approach A) | Ross, Gordon, Bagnell (DAgger) |
| RL training plus a "match the teacher" term on the student's own data (approach B) | Schmitt et al. (Kickstarting) |
| Copying a trained policy into another network | Rusu et al. (Policy Distillation) |
| Teacher and student for a legged robot | Lee et al. (ANYmal over challenging terrain) |
| A hand-written controller combined with a learned one | Silver et al.; Johannink et al. (residual learning) |

The residual-learning papers go the other way round: a learned correction on top of a hand-written controller. We
put a hand-written correction on top of our own learned policy and then train it back into that policy. We have not
found a paper that does exactly this, but we have not searched for the method itself, only for posture fixes, so we
cannot say nobody has done it.

## References

Title, authors, year and identifier of each paper below were checked on arXiv on 28 Nov 2026. The one-line
descriptions of what each method does are from our knowledge of the papers; the full texts were not re-read today.

1. S. Ross, G. J. Gordon, J. A. Bagnell. "A Reduction of Imitation Learning and Structured Prediction to No-Regret
   Online Learning." AISTATS 2011. arXiv:1011.0686. https://arxiv.org/abs/1011.0686
   The DAgger algorithm: the learner's policy is run, the expert labels the visited states, and the data is
   aggregated; early iterations mix expert and learner control.
2. S. Schmitt, J. J. Hudson, A. Zidek, S. Osindero, C. Doersch, W. M. Czarnecki, J. Z. Leibo, H. Kuttler,
   A. Zisserman, K. Simonyan, S. M. A. Eslami. "Kickstarting Deep Reinforcement Learning." 2018. arXiv:1803.03835.
   https://arxiv.org/abs/1803.03835
   A student agent trained with its RL objective plus a distillation term toward previously trained teachers.
3. A. A. Rusu, S. G. Colmenarejo, C. Gulcehre, G. Desjardins, J. Kirkpatrick, R. Pascanu, V. Mnih, K. Kavukcuoglu,
   R. Hadsell. "Policy Distillation." 2015. arXiv:1511.06295. https://arxiv.org/abs/1511.06295
   The policy of a trained agent is used to train another network to the same behaviour.
4. J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter. "Learning Quadrupedal Locomotion over Challenging
   Terrain." Science Robotics 5(47), 2020. arXiv:2010.11251. https://arxiv.org/abs/2010.11251
   A teacher policy with privileged information is trained first; a student that sees only onboard signals is
   trained to imitate it.
5. T. Silver, K. Allen, J. Tenenbaum, L. Kaelbling. "Residual Policy Learning." 2018. arXiv:1812.06298.
   https://arxiv.org/abs/1812.06298
   A learned corrective policy on top of an existing controller.
6. T. Johannink, S. Bahl, A. Nair, J. Luo, A. Kumar, M. Loskyll, J. A. Ojea, E. Solowjow, S. Levine. "Residual
   Reinforcement Learning for Robot Control." 2018. arXiv:1812.03201. https://arxiv.org/abs/1812.03201
   The control signal is the sum of a conventional feedback controller and a learned residual.

## Where our code is

| Piece | File |
|---|---|
| Posture wrapper | `collab/tools/pwrap.py` |
| Motor-limit wrapper | `collab/tools/gov95.py` |
| Wrapper searches | `collab/tools/psearch.sh`, `msearch.sh`, `egrp.sh` |
| Full check of a teacher / student | `collab/tools/t_gate.sh`, `s_gate.sh` |
| Approach B training code | "P1" block in `collab/tools/patch_objd2_alg.txt`; launcher `d5_run_p1.sh` |
| Approach A training code | `own-fast/xterra_loco/mjlab/rl/relabel_bc.py` |
