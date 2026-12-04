# Method of the last stages: rule teachers and copy training

The early stages (`train/LINEAGE.md`) are ordinary PPO with rewards, curricula and domain randomisation, described
stage by stage in `CHANGES.md`. From stage 27 (`w2a`) most stages refine the policy by **copy training**: PPO (or pure
imitation in 27–30) with a behaviour-cloning term toward a *teacher*, usually the parent policy with small
hand-written rules around it. From stage 36 (`d2a`) this is one algorithm, `TrackBCPPO`, used unchanged up to the submitted m36b.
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

**Stages 58-66** (m18v to m36b, the submission) use the same procedure. Their nine teachers are rebuilt from shipped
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
- **66 (m36b), the submission:** a rough-ground speed-estimate bias (`rbias.py`); labels on all unloaded rough and
  obstacle rows at full weight.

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
