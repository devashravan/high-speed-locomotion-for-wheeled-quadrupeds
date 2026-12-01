# How we improve a trained policy with rule teachers and copy training (for the report)

Written 1 Dec 2026. Covers the method used from m3 (30 Nov) to m14 and today's sprint work.

## 1. The starting point: what the policy is

- The policy is a neural network (an MLP actor with a speed-estimator head), trained with PPO in MuJoCo/mjlab.
- **Input:** 360 numbers = the last 6 control frames × 60 numbers per frame, oldest first:
  - velocity command (vx, vy, wz): 3
  - gyro (roll / pitch / yaw rate): 3
  - gravity direction in the body frame: 3
  - joint positions: 16
  - joint velocities: 16
  - its own last actions: 16
  - pose command: 3
- **Output:** 16 actions.
  - Hip, thigh and calf: position targets (scaled 0.125 / 0.25 / 0.25 rad per unit), tracked by the joint PD controllers. kp / kd are fixed in `deploy.yaml` and never changed.
  - Wheels: speed targets (5 rad/s per unit).
- It runs at 50 Hz. Nothing else goes in or out, so the whole behaviour is the function `actions = policy(last 6 frames)`.

## 2. The problem with retraining from scratch or with reward tuning

- Every change of reward or curriculum on this lineage has had side effects. Speed, posture, obstacles, pushes, payload, delay robustness and turning all live in one network, and a reward change moves all of them.
- Two reward runs today (m15l, m15l2, `PLAN_M15_LAUNCH.md`) either did not move the policy at all (the hold on everything else pinned it) or moved everything at once.
- We needed a way to change **one** behaviour in **one** situation and leave the rest exactly as it is.

## 3. Step one: a rule teacher, a wrapper around the trained network

A *wrapper* is a small TorchScript module that contains the trained network and sits between the robot and it. It has the same interface (360 numbers in, 16 out), so the evaluator runs it like any policy. It can do three things.

### 3a. Change what the policy sees (input side)

The network reacts to what it believes. Change one input and it produces its own, already-learned response to that situation.

| example | what is changed |
|---|---|
| `topmap.py` | Asked 6.0–6.5 m/s is shown as 6.0–7.0, so a command of 6.5 gives the robot's top speed. |
| `qcalm.py` | The forward command it sees is lowered while the trunk shakes (quiet-ground rule for obstacles). |
| `gshift.py` | Below 3.2 m/s, part of the forward motion is hidden in the wheel inputs, so the robot steps sideways or turns as if standing while the wheels carry it. |
| `wshow.py` / `wshow2.py` | The wheel speeds it sees are raised by a few rad/s. This model family ties its stride to wheel speed, so the stride opens sooner and further (today's sprint gain). |

### 3b. Change what the policy does (output side)

Add to or reshape the 16 actions before they reach the motors.

| example | what is changed |
|---|---|
| `pwrap.py` constant offsets | Thigh 0.01 rad further back, knee slightly straighter, and so on (posture fixes). |
| `pwrap.py` stride gain `ag*` | `out = new + g·(new − centre)`: same rhythm, a longer (g > 0) or shorter stroke of a chosen joint. Today: rear knee +10 %. |
| `pwrap.py` lead `ld` | `out = new + ld·(new − previous action)`: the joint moves a bit earlier (rear-thigh timing in m5). |
| `lboost.py` | Wheel speed targets +4 rad/s while the wheels are still slow at a high command (launch boost). |
| `hipcap.py` | The hip abduction target is limited, so the legs do not spread on slippery ground. |
| `tpush.py` | The thigh is pulled back harder while it sweeps backwards. |

### 3c. Decide when the change applies (gates)

This is what keeps everything else untouched. Every rule is multiplied by a 0-to-1 factor built only from the 360 inputs:

- **Forward command gate:** e.g. 0 below 5 m/s and 1 above 6.
- **Straight-command check:** |vy| < 0.05 and |wz| < 0.1, so turns and sideways motion are untouched.
- **The policy's own speed estimate:** the estimator head of the same network, averaged with its mirror image. Example: on only above 5.0–5.6 m/s, so the launch and obstacle entry are untouched (`wshow2.py`, `vg=` in `pwrap.py`).
- **Wheel speed, trunk shake** (largest roll + pitch rate over the 6 frames), and joint direction (`tpush.py`: only while the thigh sweeps back).

Because the gates use only the observation, every rule is **stateless**: a pure function of what the robot already sees, with no memory, no map and no privileged simulator data. That matters for step two.

`teacher_eq.py` checks each teacher numerically: its output must equal the trained network's exactly when standing or turning on the spot, in reverse, and when turning at 3 m/s. Every teacher used today passes with difference 0.

## 4. Step two: copy training (distillation) back into ONE network

The rules are not shipped. The rule is "one trained network, no wrappers". So the wrapper becomes a **teacher** and the trained network is fine-tuned to copy it.

- **Start:** the parent checkpoint (e.g. m14 @3289).
- **Data:** normal PPO rollouts of the *student* in the full training environment. That covers every terrain, payload, push, action delay of 0–30 ms, command mix and flipped braking law. Every state the student visits is labelled with the teacher's action for that same observation. This is on-policy labelling, the DAgger idea: the student is corrected in the states it actually reaches, not only in the teacher's.
- **Loss:** PPO loss + λ · (mean squared difference between the student's and the teacher's action means), with λ = 1000 so copying dominates. LR 2e-5; 10 critic-only updates first; about 300 actor updates (~35 min on one GPU, 4096 environments). Code: `TrackBCPPO` in `patch_objd2_alg.txt`, installed into `rl/joint_bc.py` by `patch_objd2.py`.
- **Why the network can learn it:** the teacher is a function of exactly the inputs the student has. Same input, same label, every time, so there are no contradictory labels. This is why rules must be stateless and observation-only.
- **Result:** one network that behaves like parent + rules. It is checked against the same gate as the teacher, because copying is never perfect. For example, the 10 % stride copied 0.02 of the effect in 70 updates and all of it in 310.

## 5. How we decide which rule to try

It is a measure → hypothesis → small rule → screen loop. Never "try random wrappers".

1. **Measure where the problem is**, from recorded runs (50 Hz logs of joints, torques, wheel forces):
   - `dash_loss.py`: time lost per speed band. m14 loses 1.59 s in the launch: 0.67 s below 3 m/s, 0.63 s at 3–5.
   - `dash_bands.py`: acceleration, wheel / leg motor saturation and torque per band. Below 4.5 m/s the legs are not near their limits, so the slowness is the policy's choice, not the motors'.
   - `thigh_study.py`: per joint, the share of time at the torque–speed limit, power in and out, ground vs air phase, and how fast each leg sweeps the wheel backwards. Today: m14's thighs absorb more power than they give; the rear knees do the ground work.
   - Input-swap attribution (`_fb_attr.py`): swap one input group between two situations to see which input drives a behaviour.
2. **Form one physical hypothesis.** Example: "the stride is tied to the wheel speed; on bumps the wheel speed dips and the stride stays half open."
3. **Write the smallest rule that tests it**, gated to the situation and nothing else.
4. **Screen in stages:**
   - **Laptop:** 2 seeds × 0 / 10 / 20 ms delay (`local_dash.py`, `football_dash.py`), ~10 min.
   - **Mars:** 36 seeds per delay, launch dip, wheel gap, motor limits, obstacle group, pushes, payload (`mars_dsearch.sh`), ~1 h.
   - **Only then a copy run**, with the team lead's go.
5. **Read failures and narrow the gate.** Today the wheel-speed rule was 0.3–0.5 s faster on Mars but raised the launch dip to 5.2° and lost pushes and step entries, because it also acted during the launch. The fix was not a new rule but a narrower gate (speed estimate above 5 m/s). That version kept the dip at m14's 3.6–3.7°.

What we constrain is always the same list, because it is the team's gate: launch dip ≤ 4° (mean), no nose-up, same-side wheel gap never closer than the parent, no leg spread at friction 0.2–1.0, torque ≤ 95 % of the motor curve and wheels ≤ 40–41 rad/s (reported), no falls or self-contacts at 0–20 ms delay, obstacles / pushes / payload no worse than the parent, vector tracking kept.

### Rules that failed, and what they taught us

| rule | what happened | lesson |
|---|---|---|
| Boost + lead in the launch (T1) | 0.25 s faster, but a push fall and step self-contacts | any launch change also changes obstacle entry (the policy cannot see terrain) |
| Calmer trunk (`gquiet.py`) | no effect | the hypothesis was wrong; measure before building |
| Thigh push (`tpush.py`) | +0.07 m/s at most; worse with delay | m14's speed lever is the knee, not the thigh |
| Reward runs m15l / m15l2 | no change, or everything moves | copying is controllable, reward is not |

## 6. Why it is possible at all

- **A learned policy is a fixed function.** Its behaviour in a situation is fully determined by its inputs. Change an input and you get the network's own response to a different situation, one it already knows. That is why input-side rules give smooth, natural-looking motion instead of something bolted on.
- **The robot is in closed loop.** Every changed action changes the next observation, and the network reacts to that too. So a rule is never assumed to work: it is always run in the full simulator, with delay, noise and the measured motor curve, before anything is trained.
- **Small, gated changes stay inside the range of states the network was trained on**, so its learned balance and recovery still work around them. Large or ungated changes leave that range, and that is exactly when the screens fail.

## 7. Is it from a research paper?

The individual parts are established ideas. The combination, hand-written observation-only rules as teachers followed by on-policy distillation back into one network, is our own engineering procedure. It is not taken from a single paper.

| idea | closest published work |
|---|---|
| Copying a teacher policy into a student network | Rusu et al., *Policy Distillation*, ICLR 2016 |
| Labelling the student's own visited states | Ross, Gordon, Bagnell, *A Reduction of Imitation Learning ... (DAgger)*, AISTATS 2011 |
| Combining a copy term with RL in one loss | Schmitt et al., *Kickstarting Deep RL*, 2018; Rajeswaran et al., *DAPG*, RSS 2018 |
| Teacher → student for legged robots | Lee et al., *Learning quadrupedal locomotion over challenging terrain*, Science Robotics 2020; Kumar et al., *RMA*, RSS 2021 (there the teacher is a privileged RL policy; ours is a rule around the trained policy) |
| Adding a correction on top of an existing controller | Silver et al., *Residual Policy Learning*, 2018; Johannink et al., *Residual RL for Robot Control*, ICRA 2019 (there the residual is learned; ours is hand-written and then distilled) |
| Keeping old skills while fine-tuning | Wolczyk et al., ICML 2024 (fine-tuning forgets skills in states not visited early; retention terms help) |

## 8. Where the code is

- **Rules (teachers):** `D:\inter iit\collab\tools\`
  - `pwrap.py` (offsets, stride gain, lead, gates)
  - `lboost.py`, `qcalm.py`, `hipcap.py`, `topmap.py`, `gshift.py`, `bturn.py`, `deltalat.py`, `veto.py`
  - `wshow.py`, `wshow2.py` (wheel-speed rule, all speeds / sprint only), `tpush.py`, `gquiet.py`
  - `mk_vteacher.sh` (stacks several rules into one teacher), `teacher_eq.py` (equality check)
  - The repository has copies of the older ones in `scripts/collab_tools/` (`pwrap.py`, `lboost.py`, `qcalm.py`, `patch_objd2.py`, `patch_objd2_alg.txt`). Today's new rules are only in `collab\tools` so far.
- **Copy training:**
  - `patch_objd2.py` + `patch_objd2_alg.txt` (`TrackBCPPO`, the environment block)
  - `mars_m6.sh` (launcher), `slurm_payload.sh`, `d5_go.sh`
  - The installed trainer: `collab\mars_src_m15\xterra_loco\mjlab\rl\joint_bc.py`
- **Measurement:**
  - `dash_loss.py`, `dash_bands.py`, `thigh_study.py`
  - `launch_prof.py`, `local_dash.py`, `football_dash.py`
  - `mars_dsearch.sh` (Mars screen), `egj.sh` / `d1_meas.py` on Mars
- **Record of every run:** `collab\changes_30nov_1dec.md` (m3 → m13 lineage and the rules each copied), `PLAN_M14_VECTOR.md`, `PLAN_M15_DASH.md`, `PLAN_M15_LAUNCH.md`, `plans\speed_calm_gait_plan.md` in the repository.
