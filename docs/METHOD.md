# Method of the last stages: rule teachers and copy training

The early stages (`train/LINEAGE.md`) are ordinary PPO with rewards, curricula and domain randomisation, described
stage by stage in `CHANGES.md`. From stage 27 (`w2a`) most stages refine the policy by **copy training**: PPO (or pure
imitation in 27–30) with a behaviour-cloning term toward a *teacher*, usually the parent policy with small
hand-written rules around it. From stage 36 (`d2a`) this is one algorithm, `TrackBCPPO`, used unchanged up to the submitted m38a (stage 68).
This file explains that procedure. The code of every part is in this repository.

## 1. The policy

- One MLP actor with a velocity-estimator head (`xterra_loco/mjlab/rl/estimator.py`).
- **Input:** 360 numbers: the last 6 control frames × 60 per frame. Each frame holds:
  - command (3)
  - gyro (3)
  - projected gravity (3)
  - joint positions (16)
  - joint velocities (16)
  - last action (16)
  - pose command (3)
- **Output:** 16 actions at 50 Hz.
- Its behaviour is the fixed function `action = policy(last 6 frames)`.

## 2. A rule teacher is a wrapper around the trained network

A wrapper is a TorchScript module with the same interface (360 in, 16 out) that contains the trained network.

- **Input side:** change what the policy sees, so it answers with its own learned response to that situation.
  - `topmap.py`: asked 6.0–6.5 m/s is shown as 6.0–7.0.
  - `qcalm.py`: lower the seen command while the trunk shakes.
  - `gshift.py`: below 3.2 m/s, hide part of the forward motion in the wheel inputs (the robot steps sideways or turns as
    if standing while the wheels carry it).
- **Output side:** add to or reshape the 16 actions.
  - `pwrap.py`: constant offsets, a stride gain `out = new + g·(new − centre)`, a timing lead `out = new + l·(new − previous)`.
  - `lboost.py`: launch wheel boost.
  - `hipcap.py`: hip abduction limit.
- **Gates:** every rule is multiplied by a 0-to-1 factor built only from the 360 inputs, e.g.:
  - the forward command;
  - a straight-command check;
  - the policy's own speed estimate (its estimator head, averaged with its mirror image);
  - wheel speed, trunk shake.

  So a rule acts in one situation and leaves the rest of the behaviour exactly as it was.
- **Stateless:** a rule is a pure function of the observation, with no memory and no privileged simulator data.
  That makes it learnable by the network in step 3.
- **Checks:**
  - `teacher_eq.py` checks that a teacher equals the plain network where its rules are meant to be off (standing,
    turning on the spot, reverse, turning at 3 m/s).
  - `compare_teachers.py` compares two teacher files on 20,000 observations.

The tools are in `train/teachers/`. The teacher files each stage trained with are in `checkpoints/teachers/`.

## 3. Copy training back into one network

The rules are not shipped: `final.pt` is one trained network.

- **Start:** the parent checkpoint.
- **Data:** ordinary PPO rollouts of the student in the full training environment:
  - every terrain, payload and push;
  - action delay of 0–30 ms;
  - the command mix;
  - the measured motor curve with mirrored braking on 75 % of environments.

  Each visited state is labelled with the teacher's action for the same observation (on-policy labelling, as in DAgger).
- **Loss:** PPO loss + λ · mean squared difference between the student's and the teacher's action means, with
  λ = 1000. Settings:
  - learning rate 2e-5;
  - 10 critic-only updates first, then the actor updates;
  - estimator and action noise frozen.
- **Code:** `TrackBCPPO` in `xterra_loco/mjlab/rl/joint_bc.py`. The environment side (command cohorts, holds, turn
  hold) is in `xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_arm21s_env_cfg.py` (task `Phase4-ObjD2`).
- **Why it can be learned:** the teacher is a function of exactly the inputs the student has, so the labels never
  contradict each other.
- **The result is checked like the teacher**, because copying is never perfect.

## 4. The last stages, m14 to m17a (stages 53-57)

- **Teacher `tv6`:**
  - built from m13 @2980 (stage 52) and the Phase4 tracker @6998 (stage 14) by `train/teachers/build_m14_teacher.sh`;
  - adds sideways and yaw tracking inside the trot (`deltalat.py`, `bturn.py`), a carried frame below 3.2 m/s
    (`gshift.py`) and the top-command map (`topmap.py`);
  - all of it is vetoed back to the plain top-command map while the trunk shakes or the yaw / lateral command changes
    (`veto.py`).
- The rebuilt teacher equals the file used in training (largest action difference 0 on 20,000 inputs).
- **Training:** `bash train/run_stage.sh 53_m14`, 310 updates from m13 @2980. The environment file is the exact
  environment of the original run.

**Stages 54-57** use the same procedure; their teachers are shipped as the files used (`checkpoints/teachers/`) and
their rules are listed in `CHANGES.md`:
- **54 (m15):** the legs see their wheels 4 rad/s faster in the sprint while the wheels keep their own command, capped at
  41 rad/s (`wshow3.py`); rear-knee stroke +10 % (`pwrap.py`); a gradual braking command after a stop from top speed
  (`bramp.py`).
- **55 (m16f):** longer front-knee stroke and small calf offsets in the straight sprint (`pwrap.py`); labels on flat,
  straight, unloaded rows only.
- **56 (m16g):** rear calf kept off its hip at top speed (`pwrap.py` calf offsets); labels on flat rows only.
- **57 (m17a), the submission until 4 Dec:** the quiet-ground rule (`qcalm.py`, shown command at most 3.0 m/s while the trunk shakes
  below 4.4-5.0 m/s of estimated speed) on every row, and a new task option, `XT_D2_OBS_TOP`: a share of robots on
  obstacle and rough tiles get the top commands (5.6-7 m/s) that the curriculum had kept to flat tiles. Obstacle group
  88 -> 102 of 108, no fall, same flat top speed.

**Stages 58-67** (m18v to m38, the submission) use the same procedure. Their nine teachers are rebuilt from shipped
files by `train/teachers/build_teachers_58_66.sh`, which checks each against the file used (largest action difference
0 for all nine). Rules (details in `CHANGES.md`):
- **58 (m18v):** a slope rule (`vbias.py`: the speed estimate the network reads is raised uphill, fading out towards
  25 degrees) and yaw-rate feedback on the shown yaw command; copy weight x0.1 on climbing rows.
- **59-60 (m20b, m22):** front-calf target change limited to 0.6 rad per step (`smooth.py`); stage 60 adds an action
  delay that drifts within an episode on 35 % of robots.
- **61-62 (m25, m26):** under the organiser's wheel limit (33-35 rad/s) the legs fill what the wheels cannot give
  (`gsat.py`: the wheel speed shown to the network rises only while the wheels are at their limit); on turn rows a
  copy of the parent with its wheel-speed inputs scaled x1.1218 (`fold.py`).
- **63-64 (m32, m34):** a base gait trained under the wheel limit (`model_5500`, see `checkpoints/teachers/inputs/`) with
  command feedback through the parent's speed estimate (`x6teach.py`), a wheel cap (`kcap.py`), an earlier rear-knee
  return (`kret.py`), rear-thigh offsets (`joff.py`) and a front-knee trim (`kfront.py`); the environment adds knee
  hinges, a calf-hip contact termination and wheel-gap floors.
- **65 (m35):** the team lead's proportional shake rule (`x6qteach.py`: the command drop grows with the shake above
  the flat-ground level) and the slope rule; labels also on climbs and mild rough ground.
- **66 (m36b):** a rough-ground speed-estimate bias (`rbias.py`); labels on all unloaded rough and obstacle rows at
  full weight.
- **67 (m38), the submission:** the sim-to-real stage, chosen with Steer-Search-Distil (section 6).

## 6. Stage 67: choosing the front-thigh offset with Steer-Search-Distil (SSD)

The sim-to-real tests of 5 Dec (`eval/scenario/hw2_sweep.py`; timing faults, gain errors, IMU errors, battery sag,
see `CHANGES.md`, stage 67) showed one failure mechanism behind most of m36b's falls under timing faults: at full
speed the front and rear wheels on one side touch (centre gap below ~172 mm) after a double missed command, a
drifting or jumping delay, or 20 % stiffer motors. The offset that fixes it was chosen with the same
Steer-Search-Distil procedure as the rule teachers:

- **Steer.** The operator is a constant offset added to a pair of mirror-symmetric joint targets (the two front
  thighs, action columns 1 and 5, or the two rear thighs, 9 and 13). It needs no new observation and keeps the policy
  mirror-symmetric.
- **Search.** A one-parameter grid on common random numbers (the same seeds and event phases for every candidate):
  rear thighs +0.06 / +0.08 / +0.10 / +0.15 rad, front thighs -0.03 / -0.04 / -0.07 rad, and front + rear. Gates:
  no self-contact under the timing faults and kp x1.2, held speed within ~0.15 m/s of m36b, same-side wheel gap not
  smaller. The rear offsets were rejected (the calf touches the hip under kp x1.2); front -0.04 rad passed. With one
  parameter a grid is enough; no screening design was needed. Fresh seeds (10000-10059, never used in the search)
  confirmed it: 29 failures in 960 runs against m36b's 223 on drift / jump / double miss / kp x1.2.
- **Distil.** A constant offset folds exactly into the output bias of the network, but a hand-edited network is not
  submitted. The teacher `g04` (`train/teachers/gjoff.py`) applies the offset only from forward command 5.0 m/s
  (linear to full at 6.5), so slow and mid-speed behaviour stays m36b's, and stage 67 copies it into the network
  with the stage-66 recipe (300 updates, learning rate 1e-5). `bash train/teachers/build_teacher_67.sh` rebuilds the
  teacher from the shipped m36b export and compares it with the file used.

## 7. Stage 68: the knee-fold floor, a second Steer-Search-Distil round

The team's hard-constraint suite (1348 cases after removing near-duplicates and conditions outside the challenge:
delay > 30 ms, payload > 10 kg, slope > 25 deg, obstacle > 10 cm, wheel W < 30 rad/s, non-grass surfaces) put m38 at
1252 / 1348 on seed 0. Its largest failure class was self-contact (52 cases, 46 of them knee into hip): in those runs
the calf target folds to -2.4 ... -2.9 rad, while a clean dash folds to about -2.19 rad (front) and -1.98 rad (rear).

- **Steer.** `train/teachers/steer.py` wraps the parent export with stateless output rules: a floor on the calf
  target (`cf` front, `cr` rear, rad), rate limits on the calf / thigh targets (`rf`, `rr`, `rt`, rad per 20 ms step),
  and the braking ramp of `bramp.py` (`bd`, `bv`). With every rule off it returns the parent's actions bit for bit.
- **Search.** 11 candidates, each run on the 1348 cases, seed 0, and scored against m38 on the same seed
  (`logs/eval/m38a/ssd/search_scores_1348_seed0.txt`): a screen of 8 operators (braking ramp 1.0 / 2.0 m/s: -1 each;
  calf rate limits r60 / r45: +3 / +5; thigh rate limit t70: -14; knee floors f245 / f230 / f220: +26 / +34 / +44)
  and 3 more knee-floor points (g245_210 +27, g245_200 +34, g235_220 +28). Only the knee floor removed the
  self-contact class, and the floor that is closest to the clean fold did best. The chosen operator, **f220**
  (front >= -2.2 rad, rear >= -2.0 rad, two numbers), scored 1296 (+44 over m38; 52 cases fixed, 8 broken), at
  +0.24 s per 100 m dash.
- **Distil.** Stage 68 copies f220 into m38 with the stage-67 recipe (300 updates, learning rate 1e-5; only the start
  checkpoint and the teacher changed). `bash train/teachers/build_teacher_68.sh` rebuilds the teacher from the shipped
  m38 export (max |difference| 0 on the parity inputs). The student m38a scores 1291 on seed 0 (47 fixed, 8 broken
  against m38; it keeps 42 of the teacher's 52 fixes); self-contact 52 -> 25 (knee into hip 46 -> 17), body contact
  15 -> 5. The network carries the floor itself: no wrapper is submitted.

**Selection on the test set.** The operator was chosen on seed 0 of the same suite, so the seed-0 score is optimistic.
Three checks that the search did not see: (1) seeds 1-9 of the 1348 cases: m38a 1287.6 per seed against m38 1252.4,
m40 1248.9, m36b 1245.4 (better than m38 on 9 / 9 seeds); (2) the 76-case sweep of another team branch
(`eval_scenario_dhav1w.sh` of vel-est-split-arch), 30 seeds: m38a 71.8 / 76 per seed, m38 71.1, m36b 68.5 (m38a vs
m38 +0.6, better on 15, equal on 10, worse on 5 seeds); (3) the gate battery, the sim-to-real sweep and the motor rule
(`logs/eval/m38a/`). The gain is therefore real but largest on the suite it was chosen on. Its cost: about 0.5 s more
over 100 m than m38 (peak 5.98 against 6.22 m/s at W 34), and in the 76-case sweep more unrecovered large sideways
pushes (65 against 33 of 2280 runs).

## 5. Related published work

The parts are established ideas. The combination (hand-written, observation-only rules as teachers, then on-policy
distillation back into one network) is our own procedure.

| idea | published work |
|---|---|
| Copying a teacher policy into a student network | Rusu et al., *Policy Distillation*, ICLR 2016 |
| Labelling the student's own visited states | Ross, Gordon, Bagnell, *DAgger*, AISTATS 2011 |
| A copy term inside the RL loss | Schmitt et al., *Kickstarting Deep RL*, 2018; Rajeswaran et al., *DAPG*, RSS 2018 |
| Teacher → student for legged robots | Lee et al., Science Robotics 2020; Kumar et al., *RMA*, RSS 2021 |
| Corrections on top of an existing controller | Silver et al., *Residual Policy Learning*, 2018; Johannink et al., ICRA 2019 |
| Comparing candidates on common random numbers | Glasserman & Yao, *Some guidelines and guarantees for common random numbers*, Management Science 1992 |
