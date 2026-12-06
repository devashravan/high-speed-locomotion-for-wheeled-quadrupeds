# High-Speed Blind Locomotion for the DHAV-Hy Wheeled Quadruped: Progress and Experiment Report

**Inter IIT Tech Meet 15.0, xTerra Robotics challenge. Team 4389. Report date: 29 November 2026.**
Branches covered: `rith`, `rith-run`, `deva-ft`, `hw-clean`. Exact commits audited and every raw source are in the companion
file `wheeled_quadruped_experiment_appendix.md` (cited below as **App. §n**).

---

## Abstract

**Task.** DHAV-Hy has 12 position-controlled leg joints and 4 velocity-controlled wheels. It must run a blind 100 m dash
from standing as fast as possible with a 50 Hz policy, stay stable, carry 10 kg and keep yaw control at speed.

**Approach.** The wheels saturate near 3.4 m/s, so we developed a *stroke gait*. The wheels roll close to their no-load
speed while the stance legs sweep the wheel hubs backward under the body, adding speed on top of rolling. Training used
PPO with a concurrent velocity estimator and a mirror-equivariant actor. Reward terms were set inside the motor operating
region, and touchdown terms match the wheel-rim speed to the ground. Speed curricula and robustness curricula were
staged, and a teacher anchor protected the fast skill during robustness fine-tunes.

**Results.**
- **Strongest organizer-scored result.** The submitted policy (Robust3 `model_1000`, commit `412d884`, command limit
  7.5 m/s) was listed on the public sim leaderboard of 21 Nov at **7.66 m/s "max vx", with no fall and no
  self-collision**. It placed 5th; the xTerra baseline scored 5.54 m/s.
  - We have this from our own transcription of the board. The organizers state the board is a stability aid with 8
    scenarios, not the final score.
- **Strongest internal results.** All under the legacy linear leg-motor model used until 21 Nov.
  - Best 1 s window of **7.81 m/s** and **14.6 s per 100 m** (Speed6 `model_1000`, team proxy, one dash).
  - Shortest 100 m averaged over 10 randomised worst-case worlds: **15.80 s** (Speed4 `model_1900`).
- **Re-evaluation under the judges' final motor law.** We re-ran the submitted policy under the measured leg
  torque-speed curve with braking equal to the flipped motoring curve, ruled 29 Nov.
  - At its 7.5 m/s limit it **fell in the noiseless run and in 1 of 3 noisy runs**, at 13 m.
  - At 6.0 m/s it finished all 3 noisy runs in 15.9–16.3 s, but its knee exceeded the curve's zero-torque speed.
- **Hardware.** No real-robot run has taken place yet. All "hardware-like" results in this report are simulation.

**Main contribution.** The stroke-gait formulation for a driven-wheel quadruped (§6.1). It is supported by
before/after results, not by an isolated ablation. Alongside it, an evaluation methodology that exposed simulator and
motor-model gaps: one contact parameter explained a 1.1 m/s train/evaluator gap, and a judge-faithful motor law
overturned a "ready" verdict.

---

## 1. Task and evaluation

**Robot and interface** (starter `7f3f6fb`, `submission/deploy.yaml`).

| Item | Value |
|---|---|
| Joints | 4 legs × (hip abduction, thigh, calf) position targets, plus 4 wheel velocity targets. 16-D action at 50 Hz. Physics runs at 0.5 ms in MuJoCo |
| Action scale and gains | Leg target = default + scale·a, scale 0.125 for hip and 0.25 for thigh/calf. Wheel target = 5·a rad/s, clipped to ±45. Legs kp 40 / kd 1.0; wheel kd 0.5 |
| Observation | 60 values per frame: command (3), base angular rate (3), projected gravity (3), joint position (16), joint velocity (16), last action (16), base-pose command (3). History of 6–12 frames, term-major, oldest first. Blind: no camera or LiDAR |
| Wheel | Radius R = 0.086 m. The legacy DC model gives 14 N·m stalled and 0 at 45 rad/s. Rolling ceiling about 40 rad/s·R ≈ 3.4 m/s |
| Legacy leg motor model (to 21 Nov) | Linear droop: hip/thigh 40 N·m → 0 at 19.03 rad/s; knee 80 N·m → 0 at 9.52 rad/s |
| Final leg motor law (judges, 21 Nov; braking ruled 29 Nov) | Measured P50 curve τ(ω) = min(38.71, 53.34 − 0.9759\|ω\| − 0.04997ω²), zero at 24.33 rad/s. Knee: 2× torque at ½ speed, zero at ≈12.17 rad/s. Braking uses the same curve flipped |
| Safety | A fall is 70° of pitch or roll. Self-collision is an instant fail (judge, 10 Nov) |

**Competition criteria** (problem statement). The score is 25 % hidden sim evaluation, 60 % real 100 m dash (two
attempts), 5 % novelty talk and 10 % report. The ranked qualities are:
- forward speed (the main criterion), low cost of transport (CoT) and low-speed tracking;
- yaw control at speed, no falls and no self-collision;
- a payload of at least 10 kg with the COM shifted ±7 cm in x and y and +14 cm in z, and 250 N × 0.1 s lateral pushes;
- sim-to-real transfer and blind sensing.

The organizers later added these rulings (App. §6):
- the payload cap is 10 kg and the COM shift applies to the whole robot;
- the hidden sim has no heading controller;
- policy compute is capped at 20 ms per step on a Raspberry Pi-class board;
- the final evaluation uses the measured leg curve.

**Team evaluation protocols.** None of these is an organizer score. They are not interchangeable, and every number in
§5 carries its protocol key.

| Key | Tool | What it tests |
|---|---|---|
| **P1** leaderboard proxy v1 (7 Nov) | `leaderboard_eval_dhav1w.py` | 23 gated scenarios: 2 dashes, standing, 4 payload-COM cases, 6 pushes, 3 frictions, 4 terrains, 2 yaw tests and a slalom. The dash driver is a yaw-only line follower. "Top speed" is the best 1 s window. Wheel contact condim 6 |
| **P3** proxy v3 (10 Nov) | same, rewritten | 54 gated scenarios, a velocity ladder, latency and noise, fall forensics |
| **LB** proxy at 8.5 m/s (15 Nov) | same | 57 gated scenarios, a field ladder and a 12-dash randomised series |
| **SI** hidden-check stand-in (14 Nov) | `hidden_gate_dhav1w.py` | 14 cases × 3 or 10 seeds. Every rollout is in a worst-case world: 0–40 ms latency, motors ×0.85–1.10, friction 0.4–1.2, 10–15 kg at a COM corner, 250 N pushes at speed. No heading driver |
| **MU** motor-usage dash | `motor_usage_dhav1w.py` | One flat 100 m dash with per-motor torque, speed and power. "Held" is the steady mean speed |
| **DV** scenario sweep (from 17 Nov) | `eval_scenario_dhav1w.sh` | 93 runs at the policy's own command limits. Groups: A dash, B control, C 10 kg × 7 COM positions, D pushes, E terrain ≤ 10 cm, F friction, G latency / noise / gain / torque, H stacked. Heading hold off, 3 seeds |
| **HW** hardware-like ladder (18 Nov) | `hw_ladder_dhav1w.sh` | 100 m dashes at 5.5–7.0 m/s limits; motors ×0.85/0.90; 20–40 ms latency; joints derated (kp ×0.3 within 0.05 rad of a stop); friction 0.5; 0 or 10 kg; flat or 6 cm uneven. 96 runs |
| **JG** judge-style gate (23 Nov) | `eval_judge_dhav1w.sh` | 47 runs that turn the judges' review-meet wording into numeric checks: pitch p95 under 8°, heading drift under 2 m, torque p95 under 0.95, calf margin at least 0.05 rad, and others. The thresholds are ours |
| **FL** final-law rerun (this report) | `eval_scenario_dhav1w.py --leg-curve measured --leg-brake mirror` | 100 m dashes under the judges' final motor law, with and without sensor noise (App. §5) |

Unless marked FL, every result uses the legacy linear leg law.

---

## 2. Related work and method

**Baseline.** The xTerra starter provides:
- an mjlab/MuJoCo-Warp environment with a single "Phase1" task, a plain MLP actor-critic with rsl_rl PPO, and a speed
  curriculum from 1 to 3 m/s;
- a MuJoCo sim-to-sim evaluator that uses the official MJCF with wheel contact `condim=6`.

The xTerra reference policy scored 5.54 m/s on the public board.

**Branch structure.** The history is shared, so it is told once.

```
7f3f6fb  xTerra starter ──► rith (ff76dc5): xTerra syncs, VPIES actor (0fff851), velocity-estimator actor (4939e99),
   │                        environment config (5c89af2), scattered-blocks terrain (ff76dc5)
   ├─ 0fff851 ──► rith-run (0dffd14): stroke-gait line, 5–22 Nov, 65 commits ──► submission 412d884 (20 Nov)
   │                 └─► hw-clean (b2df376): rith-run tip + 13 commits (22–23 Nov), hardware-ready gait line
   └─ ff76dc5 ──► deva-ft (f2f31fa): split-VPIES line (6–23 Nov) + Phase 3 fine-tune arms (24 Nov)
```

- `rith-run` used the velocity-estimator actor and environment config from `rith`, imported as identical commits. It
  never trained the VPIES actor and never merged the scattered-blocks terrain.
- `deva-ft` continued the VPIES line and used the scattered-blocks terrain.

**Methods adopted from the literature.** Only methods with evidence of use are listed. Details, code locations and
corrections are in App. §7.
- **PPO** [18] in every run.
- **Concurrent velocity estimator** [4] (concept from [22]). An MLP regresses the body velocity from the actor's history.
  The detached estimate is appended to the actor input.
- **Symmetry.** First mirror augmentation [3]. From 7 Nov, an exactly mirror-equivariant actor μ(s) = ½[f(s) + M_a f(M_s s)].
  This construction is prior art [23, 24].
- **HOUND** [1]: the motor operating region (MOR), a diagonal-pair gait reward, the contact-velocity penalty before
  touchdown, the base-motion penalty and 25 % restart-at-speed episodes.
  - HOUND enforces the MOR by clipping torque.
  - We add a penalty on the PD demand outside the region, on top of the simulator's own clip. This is our adaptation.
- **Constraints as Terminations (CaT)** [2], on calf stop, hip tuck, tilt, wheel gap and, briefly, the MOR and calf speed.
- **Teacher anchor** after Wołczyk et al. [7]: a KL to the frozen donor policy, only on the fast flat-dash lane.
- **VPIES** [5] without its variational scaffold, and a **skid-steer wheel feed-forward** [6]. Both are used on `deva-ft`.
- **Model soups** [16] were tried and gave no gain.

**rith-run policy.**
- Actor: a 6-frame (later 12-frame) history goes to the estimator MLP (256-128), which outputs a 3-D velocity estimate.
  The actor MLP is 512-256-128 with ELU and outputs 16 actions, made mirror-equivariant.
- Critic: an MLP on privileged state.
- Size: the submitted network has 736,403 parameters, counted from `final.pt`. Estimated Pi 4B inference is about 5.7 ms;
  this is extrapolated, not measured (App. §5).

**deva-ft policy (split VPIES).**
- The forward command is split per frame. The wheels take v_w = sign(vx)·min(|vx|, 32 rad/s·R) = up to 2.75 m/s, and the
  legs take the remainder.
- Two VPIES heads. The leg head never sees wheel state and estimates its own sweep speed vx − Rω̄. The wheel head outputs
  residuals on top of a feed-forward that compensates for rolling resistance and losses.
- Training is staged: wheels locked first, then wheels unlocked, with identical parameter shapes.

**Stroke-gait reward design (rith-run).** The kinematic identity behind the method is v_body ≈ Rω_wheel + s, where s is
the stance stroke speed.
- `stance_stroke` pays the signed backward sweep speed of grounded wheels relative to the trunk. It is gated on with
  commanded speed above about 3.2 m/s.
- `motor_operating_region` keeps the demand inside each motor's torque-speed region.
- `touchdown_rim_match`, made one-sided from Speed6, penalises a wheel whose absolute rim speed (joint, thigh, calf and
  base rotation) is slower than the axle's ground speed at touchdown.
- `front_touchdown_ahead` lands the wheel under the hip.
- Speed and robustness curricula:
  - a speed envelope that follows measured speed;
  - per-env robustness lanes (grass, payload, push, turn) with their own severity, gated against the speed lane's fall
    rate;
  - a paid-speed cap per lane, so the stick the actor sees and the speed it is paid for are separate.

---

## 3. Training evolution

![Best recorded 100 m time per stage](figures/fig1_progress_100m.png)

*Figure 1. Best recorded 100 m time from standing for each training stage, by date. Marker shape and colour give the
evaluation protocol (§1), and times from different protocols are not directly comparable. All points use the legacy
linear leg-motor model. Points right of the dashed line are the 23–24 Nov hardware-ready comparison: `hw-clean` and
`deva-ft`, evaluated at their own command limits of 2.5–5.5 m/s. Sources: App. §3.*

**Table 1. Condensed timeline.**
- "Warm" means a warm start of actor and critic weights.
- "Cap" is the training command ceiling; achieved speeds are listed separately.
- The full ledger with run folders is App. §3.

| Date | Branch @ commit | Stage | Parent | Hypothesis → intervention | Result (protocol) | Decision |
|---|---|---|---|---|---|---|
| 1–6 Nov | rith 7f3f6fb..ff76dc5 | Starter, syncs, teammate actors and terrain | — | — | infrastructure | estimator actor adopted |
| 6 Nov | rith-run a0e0ca7, a7173d5 | highspeed_run (HOUND + trot reward) | scratch | A gait reward makes it run → trot gait, dash lanes | **rolls on 4 wheels at about 3.4 m/s**; cap frozen at 3.8; 33.3 s at a 4.0 command (course) | rolling is a local optimum the reward never leaves → pay for stroke |
| 6 Nov | f5ea671 | highspeed_stride | run2 2800 (warm) | Legs sweep the wheels backward inside the MOR → `stance_stroke`, `beyond_roll_speed`, MOR penalty | **first running gait, 21.76 s per 100 m**, about 4.8 m/s cruise (course, single run). Same policy fails the P1 gate: 182 self-contacts | keep stroke; fix stability |
| 6–7 Nov | 72759a4, 1e25c12 | stride2, diagnosis, stride3 | stride 2000 | Gentler fall bars; then symmetry + hardware penalties | stride2: 20.8 s but 180 self-contacts. Diagnosis: asymmetric posture, slip at touchdown. stride3: 0 self-contacts | mirror symmetry |
| 7 Nov | d0dd004 | gait mirror (equivariant actor) vs augmentation | stride3 1500 | Exact symmetry beats augmentation | **21.6 s vs 23.0 s; 3 cm vs 17 cm drift; both 23/23** (P1, one run each) | equivariant actor everywhere after this |
| 7 Nov | 0d2c7a2 | sim-gap diagnosis | — | Why is the evaluator slower than training? | wheel `condim` 3 → 6 explains it alone: 5.79 → 4.65 m/s in a one-factor-at-a-time sweep. Our check: 5.75 vs 4.86 m/s | train with evaluator contact |
| 7–8 Nov | 9ca6832 | gait_eval (CaT incl. MOR, evaluator physics) | mirror 1999 | Constraints fix hardware margins | 23/23 but **stall band**: commands of 2–3.5 m/s from rest reach only 0.02–0.13 m/s | added a stall guard; "never select on 23/23 alone" |
| 8 Nov | 73b8814 | **Sprint** (reweighting, step-start lane, CaT on calf/hip/tilt) | mirror 1999 | — | **model_700: 5.79 m/s best 1 s, 18.7 s, 23/23, MC 8/8** (P1). Stall returns after about 1000 iterations | candidate; drop CaT next |
| 8–9 Nov | 0a3ec1a | Sprint2 (no CaT, overspeed penalty, lateral slip) | S700 | — | **model_1400: 5.66, 19.0 s, no stall at 14/14 checkpoints, yaw score 0.87 at 2.7 m/s** | all-round candidate |
| 9 Nov | 2b23562 | model soups A/B/C | S700, S2 | Weight averaging smooths noise | none beats S700 | negative; dropped |
| 9–10 Nov | 21dad93, f67a1c6 | Sprint3, Sprint4 | S2 1400 | Std was frozen at its cap; the reward ceiling is the limiter | Sprint3 plateaus at exactly **6.00 m/s** = reward ceiling. Sprint4 with the ceiling raised to 7.5: **6.50 m/s, 17.10 s** (P1) | reward ceilings act as speed ceilings |
| 11–13 Nov | a727829, 760150a, e8aae99, 3ee49df | Sprint5–8: latency DR, wheel clearance, calf stop + CaT, HOUND gait terms, hard terrain | S4 300 | Hardware margins at speed | Sprint6 1999: 17.6 s, 54/54 (P3), 7/70 sprint-test failures, 0 % past calf stop. Sprint7 and 8 no better | S6 1999 internal pick |
| 14 Nov | 190927b, 90bdc3c | Sprint9: every worst case at once, then staged | S8 1200 | Train the hidden-check worst cases | speed collapse, then restart. 2700: 0 falls at 5.5 (SI 42 runs), 18.3 s | robust, but envelope stuck at 6.9 |
| 15 Nov | f201241..e1630f6 | Speed probe, Speed2, Speed3 | S9 2999 | Free the speed | Speed2 700: held 7.38 m/s, **16.13 s mean over 10 worst-case seeds**. Speed3 500: 14.82 s (MU) | largest speed gain of the project |
| 15–16 Nov | 2c4f99a..5fa12c1 | Speed4–6: ratio envelope, wheel-spin fix, leg height, front stance | S3 500 | Fix the front stance | **Speed6 1000: 7.81 m/s best 1 s, 14.6 s, 56/57** (LB; fails one curb at 1 m/s). Speed4 1900: **15.80 s mean over 10 SI seeds** | fastest family |
| 16 Nov | 024b267, 23f6c1f | Four questions: Robust7.7 ± anchor, Knee70, Tall | S6 1000 | Robust without losing speed? Is the knee or the geometry the limit? | anchor +0.20 m/s mean (12 of 13 checkpoints); Q1 400 **14.28 s** (MU, single dash); lanes never hardened; Knee70 and Tall no gain | keep anchor; fix the lane gate |
| 17–18 Nov | cf94981..7317dab | Robust2/3/4/5, DV sweep, HW ladder | Q1 1300 → R3 | Curbs at speed, line holding, payload steering | **Robust3 1000: DV 81/93, 0 in-spec failures; 67/71 at 10 seeds; HW 7/96 falls** (all on 6 cm uneven). Robust4/5: no improvement; payload yaw bias about 0.2 rad/s remains | submit R3 1000 at 7.5 m/s |
| 20 Nov | **412d884** | **Submission** | R3 1000 | — | public board, 21 Nov: **7.66 m/s, no fall or self-collision, 5th** | — |
| 20–22 Nov | 3a3a1de..0dffd14 | estimator probe; measured leg curve in evaluators | R3 1000 | Can the inputs support payload / contact heads? | payload mass R² 0.94, COM y 0.99. R3 under the measured curve (plateau braking): 14.84 s vs 15.85 s linear, single dash | the payload turn is a steering-authority problem, not sensing |
| 22–23 Nov | hw-clean 7faf418..b2df376 | HwGait Roll / Trot / Skim; JG gate; comparison | scratch | A calm, staged gait with a flight budget | **only Roll trained** (model_1999, 2.5 m/s cap). Compared the split-VPIES `model_2999` and two teammate checkpoints | split-VPIES 2999 chosen as base |
| 24 Nov | deva-ft f2f31fa | Phase 3 fine-tune: E0 control / Speed lane / Yaw lane | split-VPIES 2999 | One change per arm | E0 best (DV 82/93 at a 4.0 cap). Speed lane: no faster. Yaw lane: worse | split-line speed stays below 5 m/s |
| 29 Nov | workspace (this report) | FL rerun of the submission | R3 1000 | Final motor law | **falls at the 7.5 limit** (noiseless, 1/3 noisy); finishes at ≤ 6.5 with knee over its curve | §5.4 |

**Why the training moved between stages.**
- Each restart had a measured cause: rolling at the wheel ceiling, self-contact from asymmetric posture, a stall band
  from CaT, a reward ceiling, and speed collapse when every worst case was switched on at once.
- Speed rose from 22.0 s to 14.6 s over 100 m in ten days. Robustness work after 16 Nov kept the speed (anchor) but
  did not remove the off-centre payload turn or the wheel brushes on obstacles.
- From 18 Nov, the judges' statements on joint derating, latency and the measured motor curve moved the work towards
  evaluation under harsher physics, the `hw-clean` line, and comparison with teammates' calmer gaits.

---

## 4. What each major intervention taught us

1. **Wheels alone cap the speed.** Without a reward for speed beyond rolling, PPO converges to four-wheel rolling at
   about 3.4 m/s. A dense stroke reward produced a running gait within about 300 warm-started iterations.
2. **Exams must exclude impossible robots.** A fall bar that counted heavy-payload and ice cases froze the speed
   curriculum at 4.7 m/s. Gates relative to the speed lane fixed this (Robust2/3).
3. **Symmetry: posture before timing.** Self-contact came from an asymmetric posture. An exactly equivariant actor removed
   it, and beat augmentation on time and drift (one run each).
4. **Match the evaluator's contact physics.** A single parameter, wheel `condim` 3 vs 6, made training-log speeds about
   1.1 m/s optimistic.
5. **CaT can cause stalls.** CaT with motor-region and calf-speed constraints produced a launch stall at 2–3.5 m/s.
   Removing CaT removed it at all 14 checkpoints. Narrow CaT (calf, hip, tilt, wheel gap) was later reintroduced.
6. **Reward ceilings become speed ceilings.** Sprint3 held exactly the 6.0 m/s reward ceiling. Raising it gave
   +0.5 m/s in 300 iterations.
7. **Measure before tuning.** The motor-usage tool showed:
   - wheels at their zero-net-thrust speed;
   - the thigh at peak torque in swing;
   - the calf saturated with 10 kg.

   It also disproved several of our own inferences. The levers we chose from it gave at most +0.15 m/s.
8. **Touchdown wheel-speed matching.** An earlier rim-speed metric used the wheel *joint* speed and misread leg sweep as
   skid (0.688 → 0.000 m/s after the fix, checked in MuJoCo).
   - The symmetric version then taxed useful over-spin: front touchdown wheel speed fell from 39 to 22 rad/s.
   - The one-sided version restored it to 35.7 rad/s.
   - No ablation isolates its effect on speed (§5.3).
9. **Robustness fine-tunes need an anchor.** Without the teacher anchor, mean held speed was 0.20 m/s lower.
10. **Lowering the command limit is not a safety margin.** Failures on DV and HW moved between limits instead of
    shrinking.
11. **Selecting on one simulator setting is fragile.** The submission was clean on DV under the linear law. Harsher or
    truer physics eroded that: the HW ladder, then the final motor law (§5.4).

---

## 5. Results and ablations

### 5.1 Headline results with their conditions

All rows are MuJoCo with the official MJCF. Speeds are in m/s. "Best 1 s" is the highest 1 s moving average of
world-frame speed. "Held" is the steady-state mean. n is the number of rollouts.

| Checkpoint | Protocol, command | Held | Best 1 s | 100 m (s) | Completion / gate | Falls | Self-contacts | n | Source |
|---|---|---|---|---|---|---|---|---|---|
| Stride 2000 (6 Nov) | course, 5.5 | ~4.8 (read off a plot) | — | 21.76 | finished | 0 | (P1: 182) | 1 | App. §4.1 (raw CSV) |
| Sprint 700 | P1, 5.5 | 5.66 (dash mean) | 5.79 | 18.7 | 23/23, MC 8/8 | 0 | 0 | 1 per scenario | raw scorecard |
| Sprint2 1400 | P1, 5.5 | — | 5.66 | 19.0 | 23/23, stall guard 14/14 | 0 | 0 | 1 per scenario | raw scorecard |
| Sprint4 300 | P1, 7.0 | — | 6.50 | 17.10 | 23/23 | 0 | 0 | 1 per scenario | raw scorecard |
| Speed2 700 | SI, 8.0 | 7.38 nominal / 7.06 worst | — | 16.13 mean (best 14.66) | 10/10 | 0 | 0 | 10 | doc §38 |
| Speed4 1900 | SI, 8.0 | 7.55 / 7.29 | — | **15.80 mean** | 10/10 | 0 | 0 | 10 | doc §42 |
| **Speed6 1000** | LB, 8.5 | 7.76 (MU) | **7.81** | **14.6** | 56/57 (curb stall), series 12/12 | 0 | 0 | 57 + 12 | doc §48 |
| Robust7.7 Q1 400 | MU / LB, 8.5 | 7.86 | 7.89 | **14.28** (MU) | LB 55/57; DV@7.5 72/93 | 6 in-spec (DV) | 3 | 1 / 57 / 93 | doc §51, §56 |
| **Robust3 1000 (submitted)** | DV at 7.5 and 7.7 | 7.51 at 7.5 (MU) | — | — | **81/93, 0 in-spec failures** | 0 | 0 | 93 | doc §59 |
| Robust3 1000 | DV A+E at 7.5, 10 seeds | — | — | — | 67/71 | 3 | 1 brush | 71 | doc §59.6 |
| Robust3 1000 | HW, limits 5.5–7.0 | — | — | 10 kg flat 21.4–21.7 | — | 7/96 (all on 6 cm uneven) | 5 brief (≤ 0.02 s) | 96 | doc §59.10 |
| Robust3 1000 | **organizer public leaderboard**, limit 7.5, yaw ±0.5 | — | "max vx" **7.66** (definition not disclosed) | — | no fall, no self-collision; 5th | 0 | 0 | 8 organizer scenarios | `judge_discord.md` @318d310 |
| Split-VPIES 2999 (`deva-ft` donor) | DV / JG at 5.0 | 4.75 | — | 22.2 | DV 68/93; JG 205 FAIL | 4 (JG) | 10 JG FAILs | 93 / 47 | hw-clean doc §64 |
| deva-ft E0 799 | DV / JG at 4.0 · 4.9 | 4.00 · 4.62 | — | 26.3 · 22.8 | **82/93** · 73/93 | — | — | 93 | stash doc §70 |

**Baseline comparison.**
- The organizer board lists the submitted policy at 7.66 m/s against the xTerra baseline's 5.54 m/s: **+2.12 m/s
  (+38 %)**. Both are organizer measurements under the board's undisclosed "max vx" definition.
- Internal, same protocol P1 (legacy law):
  - first running gait (stride 2000): 4.84 m/s best 1 s and 22.0 s;
  - Sprint4 300: 6.50 m/s and 17.10 s;
  - change: **+1.66 m/s (+34 %) and −4.9 s (−22 %)**.

### 5.2 Comparable robustness, same protocol (DV at each policy's own limit, legacy law, 3 seeds)

| Checkpoint (limit) | DV in-spec pass | vs best teammate reference that passed organizer stability (73/93 at 5.5) |
|---|---|---|
| Robust3 1000 (7.5) | 81/93 (87.1 %) | **+8.6 pp** |
| Sprint9 2700 / Speed6 1000 | 80/93 / 78/93 | +7.5 / +5.4 pp |
| Robust3 1000, A+E at 10 seeds | 67/71 (94.4 %) | +21.1 pp vs the reference's 52/71 (73.2 %) |
| deva-ft E0 799 (4.0) | 82/93 (88.2 %) | +9.7 pp, at a 3.5 m/s lower limit |

DV results at different limits are not comparable on speed. A policy run at a lower limit faces easier cases.

### 5.3 Controlled comparisons and ablations

Only comparisons that change one thing from the same parent are listed. All are single training seeds.

| Comparison | Change | Result | Strength |
|---|---|---|---|
| Equivariant actor vs mirror augmentation | actor symmetry | 21.6 s vs 23.0 s; drift 0.03 vs 0.17 m; both 23/23 (P1) | one run each |
| Sprint2 (no CaT) vs Sprint (CaT on calf/hip/tilt) | CaT removed, plus 3 small changes | stall guard passes at 14/14 checkpoints vs 4–10 failures; calf margin −0.007 → −0.062 rad | not a single change; CaT is the most likely cause |
| Teacher anchor: Q1 vs Q2 | anchor KL on the speed lane | mean held speed 7.71 vs 7.51 m/s; faster at 12 of 13 checkpoints (MU) | **the only clean A/B on the speed line**; 1 seed, 1 dash per checkpoint |
| Wheel contact condim 6 vs 3 | one simulator parameter | 4.65 vs 5.79 m/s on one policy | one-factor-at-a-time sweep |
| Reward ceiling 6.0 vs 7.5 m/s (Sprint3 → Sprint4) | ceiling plus 4 terms | 6.00 → 6.50 m/s | before/after |
| deva-ft E0 vs Speed lane vs Yaw lane | one lane per arm, same donor | Speed: best held 4.84 m/s but every 100 m slower (23.5–26.8 vs 22.8 s). Yaw: yaw at 4.9 m/s fell 33 % → 28 %, +10 JG FAILs | one seed per arm; all arms had an uncommitted payload/push patch |
| Model soups vs parents | weight averaging | none beats Sprint 700 on 100 m; one soup fell on blocks | negative |
| Knee70, Tall pose, thigh kd 0.5 | one structural knob each | means 7.57 / 7.73 / 7.67 vs Speed6 7.76; no gain | 7–14 checkpoints × 1 dash |

**No isolated ablation exists** for:
- `stance_stroke`, the MOR penalty, one-sided `touchdown_rim_match`, the velocity estimator;
- VPIES, the wheel feed-forward and the command split.

Speed6's +0.15 m/s held-speed gain over Speed5 came from five simultaneous changes and is within single-dash noise
(±0.1–0.2 m/s).

### 5.4 Failures, regressions and the final-law re-check

**Stall bands and speed/stability trades.**
- **Stall bands:**
  - gait_eval at 2–3.5 m/s from rest;
  - Sprint after about 1000 iterations;
  - the curb stall at 1 m/s on Speed6 and Q1;
  - the submitted policy undershoots at 3 m/s (2.75 held).
- **Speed/stability regressions:**
  - stride2: +0.5 m/s but 180 self-contacts;
  - Q1 400: fastest dash, yet 6 in-spec DV falls;
  - Speed6 roll sd 0.94 → 1.22°;
  - Robust4 fall share doubled with no cap moving.

**Good in training, failed in evaluation.**
- gait_eval passed 23/23 while refusing to move.
- Sprint9's first launch collapsed to under 4 m/s once every worst case was on.
- The Robust7.7 lanes never left severity 0, because the absolute 8 % fall gate sat below a 25–40 % base rate.

**Persistent failures.**
- **Off-centre 10 kg payload:** a steady yaw bias of about 0.2 rad/s turns the robot. This happens on every
  checkpoint, including the organizer-passed reference. The estimator probe shows the payload is observable
  (R² 0.94), so this is a steering-authority problem.
- **Yaw at speed:** 20–40 % of a commanded yaw step at 6+ m/s on the stroke line, and 26 % at 5 m/s on the split-VPIES
  donor.

**Final motor-law re-check of the submission** (FL; this report; raw outputs in App. §5). Robust3 `model_1000` from
commit `412d884`, its committed `deploy.yaml`, flat ground, 100 m from standing, heading hold off.

| Leg law | Command | Sensor noise | Result | 100 m (s) | Held | Knee speed peak (rad/s) | Knee past stop (rad) | Self-contact |
|---|---|---|---|---|---|---|---|---|
| legacy linear | 7.5 | off | finished | 15.10 | 7.36 | 11.4 | 0.05 | no |
| measured, flipped braking | 7.5 | off | **fell at 12.9 m, 3.2 s (base contact)** | — | — | 32.6 | 0.20 | yes |
| measured, flipped braking | 7.5 | on, 3 seeds | **2 finished (16.5–16.7 s), 1 fell (pitch)** | 16.5–16.7 | 7.04–7.13 | 23.5–28.3 | 0.11–0.20 | **3/3** |
| measured, flipped braking | 7.0 / 6.5 / 6.0 / 5.5 / 5.0 | off | all finished | 15.95 / 15.45 / 16.04 / 17.56 / 20.26 | 7.06 / 7.04 / 6.95 / 6.03 / 5.05 | 18.2–24.7 | 0.09–0.17 | at 7.0 only |
| measured, flipped braking | 6.0 | on, 3 seeds | 3/3 finished | 15.88–16.31 | 6.65–7.01 | 21.9–22.3 | 0.11–0.12 | 0/3 |

Under the final law the policy runs *faster* than commanded at 5.5–6.5 m/s. Its knees exceed the curve's zero-torque
speed of about 12.17 rad/s at every command, and it crosses its calf stop. The 7.66 m/s board result predates this law.
**The submitted command limit of 7.5 m/s is not safe under the law the judges will use.** Running with a 6.0 m/s limit
finished every run here, but is still outside the team's own motor-limit criteria. The leaderboard result
therefore should not be extrapolated to the hidden sim or to hardware.

### 5.5 Best observed checkpoints by objective

| Objective | Checkpoint | Evidence | Status |
|---|---|---|---|
| Flat sprint speed | Robust7.7 Q1 `model_400` (14.28 s; best 1 s 7.89 m/s) and Speed6 `model_1000` (14.6 s; 7.81 m/s) | single dashes, legacy law | evaluated; not selected (Q1: 6 DV falls; Speed6: curb stall) |
| Shortest repeatable 100 m | Speed4 `model_1900`: 15.80 s mean over 10 worst-case worlds | SI, 10 seeds, legacy law | evaluated; not selected (10 kg speed dropped) |
| Robustness | Robust3 `model_1000` (DV 81/93, 67/71 at 10 seeds); on the split line, deva-ft E0 799 at a 4.0 m/s cap (82/93) | DV, legacy law | R3 1000 **selected and submitted**; E0 evaluated only |
| Organizer-scored | Robust3 `model_1000`: 7.66 m/s on the public board | organizer, 8 scenarios | scored (stability aid, not the final score) |
| Deployment readiness | **None verified on these four branches.** Split-VPIES `model_2999` was chosen as the base for hardware-oriented fine-tuning (pitch 5.5°, finishes with 30 ms latency) | JG, latency pair, legacy law | selected as a training base only |

The optima differ because speed came from an aggressive gallop (flight about 49 % of the time at 7.5 m/s), which the
hardware-oriented checks penalise: pitch, latency, motor saturation, calf margin. The calmer split-VPIES gait stays
below 5 m/s.

### 5.6 Other recorded measures

| Measure | Value | Conditions |
|---|---|---|
| Cost of transport (mechanical) | 0.48–0.50 at about 7.6–8 m/s (Speed3 to Speed6) | MU, legacy law |
| CoT in the rolling band | 0.95 at a 3.5 m/s command (Robust3 1000) | workspace run, 26 Nov; motor law not recorded |
| Motor usage at 8 m/s | wheels 85 % of no-load (zero-net-thrust point); thigh at peak torque in swing; calf torque p95 100 % in stance; about 80 % of leg power goes to swing | MU, Speed3 500 |
| Joint margin | calf past stop −0.088 rad under HW derating; −0.05 rad nominal (legacy law) | HW, FL |
| Onboard inference | Robust3 1000 not timed on a Pi. Measured on a Pi 4B: other candidates 2.9–15.3 ms per step at worst, all under the 20 ms cap | workspace doc §69, 28 Nov |
| Low-speed tracking | lateral command not tracked (0/6); yaw at 2–3 m/s 40–50 % of command | R3 1000, gate sample, 22 Nov |

---

## 6. Contributions and limitations

### 6.1 Contributions, with the closest prior work

1. **Stroke gait for a driven-wheel quadruped.** This is the main contribution.
   - *Inherited:* HOUND's motor operating region and its gait, contact-velocity and base-motion terms [1]; the reward
     vocabulary of [17].
   - *Ours:* treating speed above wheel saturation as v ≈ Rω + s and paying the signed stance stroke s. Also a penalty
     form of the MOR on top of clipping, and per-touchdown matching of the *absolute* wheel-rim speed (one-sided).
   - *Evidence:* the stroke reward turned a 3.4 m/s rolling optimum into a running gait, then to 7.8 m/s best 1 s in ten
     days. These are before/after results with several changes at once; there is no isolated ablation.
   - *Claim:* to our knowledge, a reward on the leg-added speed *on top of driven, saturated wheels* has not been
     described for wheeled-legged RL. The closest works are legged-only (HOUND) or skate on passive wheels [30]. The
     literature search was not exhaustive.
2. **Simulator and motor-model audits.**
   - *Inherited:* sim-to-sim validation in MuJoCo is standard.
   - *Ours:*
     - a one-factor-at-a-time audit that traced a 1.1 m/s train-vs-evaluator gap to wheel `condim`;
     - an absolute-spin slip decomposition that separates leg-carried rim motion from true slip;
     - a final-law re-check that reversed the "ready" verdict on the submission (§5.4).
   - *Claim:* an engineering and methods contribution with high credibility, not a scientific novelty.
3. **Recipe for robust fine-tuning that keeps speed.**
   - *Inherited:* ADR-style widening [25], velocity-grid curricula [26], forgetting mitigation [7].
   - *Ours:* lane-partitioned severities gated relative to the speed lane; separate paid and commanded speeds; a masked
     teacher anchor.
   - *Evidence:* one controlled ablation (anchor, +0.20 m/s mean held speed).
   - *Claim:* a recipe with a small ablation.
4. **Judge-faithful evaluation harness.**
   - *Inherited:* latency and motor domain randomisation are standard; the measured curve and the braking rule are
     organizer data.
   - *Ours:* a hidden-check stand-in, a ladder with joint derating near stops, a numeric judge-style gate, and the
     measured-curve evaluator.
   - *Claim:* methodology. It has not been validated against hardware.
5. **Split-VPIES actor** (the `deva-ft` line).
   - *Inherited:* VPIES [5], nominal wheel feed-forward [6], the leg-position / wheel-velocity split [20].
   - *Ours:* a per-frame command split between a capped wheel path and a leg path with its own sweep-speed estimator, and
     a shape-identical wheel unlock.
   - *Evidence:* single runs; 4.96 m/s at a 5 m/s command; chosen as base for its posture and latency tolerance.
   - *Claim:* an architecture contribution without ablation.

The mirror-equivariant actor is **not** claimed as novel [23, 24].

### 6.2 Limitations and open failures

- **Motor law.** Every result before 21 Nov, including every selection decision, used the legacy linear leg law. Under
  the final law the submission fails at its command limit (§5.4). No checkpoint on these branches has been retrained on
  the final law.
- **Statistics.** All training runs are single seeds. Most speeds are single dashes, with ±0.1–0.2 m/s between
  neighbouring checkpoints. Robust3 1000 was picked from 15 checkpoints at 3 seeds, which carries selection-on-noise risk;
  10 seeds showed about 4 % terrain falls.
- **Unresolved behaviours:**
  - the off-centre-payload turn;
  - weak yaw at speed (20–40 %);
  - no lateral tracking on the submission;
  - brief wheel brushes on 10 cm obstacles;
  - calf margin under derating.
- **Evidence gaps.** Most raw evaluation folders from 14–24 Nov stayed on the training cluster. Those numbers are as
  recorded in commit-pinned logs, not re-verified (App. §8).
- **Hardware transfer.** No real-robot run of any policy has taken place. The only on-device measurement is policy
  inference timing on a Pi 4B. Hardware-relevant evidence is limited to:
  - the measured curve, latency, derating and noise in simulation;
  - which models finish with 30 ms of latency (the split-VPIES donor finished; a teammate MoE checkpoint did not);
  - the FL re-check above.

---

## 7. Conclusion

**Achieved against the competition objectives.**
- *Speed.* Over 19 days the team took DHAV-Hy from wheel-limited rolling at 3.4 m/s to a leg-driven stroke gait. Under
  the legacy motor model it reached a best 1 s of 7.8 m/s and 14.3–14.6 s over 100 m. The submitted policy scored
  7.66 m/s with no fall or self-collision on the organizer's public board.
- *Stability and robustness.* The robustness work kept that speed and passed 81 of 93 internal scenarios.

**What remains open.**
- Payload steering and yaw authority at speed were not solved.
- The final-law re-check in this report shows the speed came partly from knee speeds the real actuator cannot deliver.
  The submission's command limit must be lowered or the policy retrained under the final law before the hardware run.
- The `hw-clean` and `deva-ft` lines moved towards calmer, more hardware-tolerant gaits (pitch, latency, heading). They
  stayed below 5 m/s on these branches.

---

## References

Verified against primary sources on 29 Nov 2026. [1]–[21] have evidence of use in the code or config; [22]–[30] are
related work found during this review.

1. Y.-H. Shin, T.-G. Song, G. Ji, H.-W. Park, "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion," arXiv:2312.17507, 2023. Extended version: IEEE Robotics & Automation Magazine, 2025.
2. E. Chane-Sane, P.-A. Léziart, T. Flayols, O. Stasse, P. Souères, N. Mansard, "CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning," IEEE/RSJ IROS, 2024. DOI 10.1109/IROS58592.2024.10802334.
3. M. Mittal, N. Rudin, V. Klemm, A. Allshire, M. Hutter, "Symmetry Considerations for Learning Task Symmetric Robot Policies," IEEE ICRA, 2024. arXiv:2403.04359.
4. S. Zhou, S. Liu, R. Wang, "Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains," IEEE/RSJ IROS, 2025. DOI 10.1109/IROS60139.2025.11247698.
5. Y. Ma, H. Yu, K. Guo, B. Xing, X. Ren, D. Zheng, "VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning," IEEE RA-L 11(4):5119–5126, 2026. DOI 10.1109/LRA.2026.3666686.
6. X. Yang, W. Yang, K. He, B. Yang, Y. Sui, Y. Mo, "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection," IEEE/RSJ IROS, 2025. DOI 10.1109/IROS60139.2025.11246912.
7. M. Wołczyk et al., "Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem," ICML, PMLR 235, 2024.
8. S. Chamorro, V. Klemm, M. de la Iglesia Valls, C. Pal, R. Siegwart, "Reinforcement Learning for Blind Stair Climbing with Legged and Wheeled-Legged Robots," arXiv:2402.06143, 2024.
9. B. Deng, L. Rossini, J. Wang, W. Wang, D. Kanoulas, N. Tsagarakis, "Learning to Recover: Dynamic Reward Shaping with Wheel-Leg Coordination for Fallen Robots," arXiv:2506.05516, 2025.
10. R. Li et al., "CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning," arXiv:2509.02986, 2025.
11. Y. Dong et al., "MARG: MAstering Risky Gap Terrains for Legged Robots with Elevation Mapping," arXiv:2509.20036, 2025.
12. W. Sun et al., "ULC: A Unified and Fine-Grained Controller for Humanoid Loco-Manipulation," arXiv:2507.06905, 2025.
13. Liang et al., "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion," IEEE ICRA, 2025. arXiv:2403.20001.
14. K. Lan et al., "Influence of Longitudinal Center of Mass Position on Load Distribution in High-Speed Quadrupedal Locomotion," Biomimetics 11:565, 2026. DOI 10.3390/biomimetics11080565.
15. C. Bai et al., "HORIZON: Recoverability-Governed Curriculum for Physical-Domain Scaling," arXiv:2606.05143, 2026.
16. M. Wortsman et al., "Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time," ICML, 2022.
17. N. Rudin, D. Hoeller, P. Reist, M. Hutter, "Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning," CoRL, 2021.
18. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov, "Proximal Policy Optimization Algorithms," arXiv:1707.06347, 2017.
19. G. B. Margolis, P. Agrawal, "Walk These Ways: Tuning Robot Control for Generalization with Multiplicity of Behavior," CoRL, 2022.
20. M. Bjelonic et al., "Whole-Body MPC and Online Gait Sequence Generation for Wheeled-Legged Robots," arXiv:2010.06322, 2020.
21. Z. Song et al., "A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability" (FLORES), IEEE RA-L 11(6), 2026. DOI 10.1109/LRA.2026.3688384.
22. G. Ji, J. Mun, H. Kim, J. Hwangbo, "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion," IEEE RA-L 7(2), 2022. DOI 10.1109/LRA.2022.3151396.
23. Z. Su et al., "Leveraging Symmetry in RL-based Legged Locomotion Control," IEEE/RSJ IROS, 2024. DOI 10.1109/IROS58592.2024.10802439.
24. F. Abdolhosseini, H. Y. Ling, Z. Xie, X. B. Peng, M. van de Panne, "On Learning Symmetric Locomotion," ACM SIGGRAPH MIG, 2019.
25. OpenAI et al., "Solving Rubik's Cube with a Robot Hand," arXiv:1910.07113, 2019.
26. G. B. Margolis, G. Yang, K. Paigwar, T. Chen, P. Agrawal, "Rapid Locomotion via Reinforcement Learning," RSS, 2022.
27. J. Lee, M. Bjelonic, A. Reske, L. Wellhausen, T. Miki, M. Hutter, "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots," Science Robotics 9(89), 2024. DOI 10.1126/scirobotics.adi9641.
28. M. Bjelonic et al., "Keep Rollin' — Whole-Body Motion Control and Planning for Wheeled Quadrupedal Robots," IEEE RA-L, 2019. arXiv:1809.03557.
29. J. Sun et al., "ATRos: Learning Energy-Efficient Agile Locomotion for Wheeled-legged Robots," arXiv:2510.09980, 2025.
30. H. Wang, Z. Fang, J. Hanna, X. Xiong, "Efficient and Versatile Quadrupedal Skating: Optimal Co-design via Reinforcement Learning and Bayesian Optimization," arXiv:2603.18408, 2026.

Software: mjlab and MuJoCo / MuJoCo-Warp (Apache-2.0), rsl_rl 5.4.0 (BSD-3-Clause). Robot model and actuator
characterisation by xTerra Robotics.

The evidence appendix is the separate file `wheeled_quadruped_experiment_appendix.md`.
