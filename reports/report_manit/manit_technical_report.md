# From Rolling to Leg-Driven Running on DHAV-Hy: the `manit` Branch

**Inter IIT Tech Meet 15.0, xTerra Robotics high-speed wheeled-quadruped challenge. Team 4389. Report date: 29 November 2026.**
Audited revision: `origin/manit` at `6e99682` (25 Nov 2026). No local `manit` branch exists.
Exact commits, run IDs, raw result paths and commands are in `manit_experiment_appendix.md` (cited as **App. §n**).

---

## Abstract

**Task.** DHAV-Hy has 12 position-controlled leg joints and 4 velocity-controlled wheels, driven by a 50 Hz policy. The
competition asks for a blind, robust and controllable 100 m dash from standing that is as fast as possible.

**Approach.** The `manit` branch starts from a teammate's estimator-based PPO policy and makes five moves:
1. a privileged teacher distilled into a blind student, with DAgger and mirror augmentation;
2. rewards and curricula that switch propulsion from the wheels to the legs at the wheels' rolling limit;
3. a clocked trot reference that is later relaxed;
4. a training-free mirror-averaging wrapper that also mirrors the gait-clock phase;
5. competition-focused fine-tunes (Phases 13–16), adding evaluator-matched wheel contact, 10 cm features, payload with a
   shifted centre of mass (COM), and stance constraints.

**Strongest verified results.** All are team simulations; there is no official score for any of these models.
- **Robustness:** `p15_1500` passed **107/114** cases of the team scenario sweep (legacy linear motor model, heading hold on).
- **Speed:** `p13_3500` held **5.80 m/s** and ran **18.29 s per 100 m**, single run.
- **Under the judges' final motor law** (measured leg torque-speed curve, braking = flipped motoring curve, as ruled on
  29 Nov):
  - `p14_1500` holds **6.38 m/s** and runs **16.87 s** on a flat 100 m dash at a 6 m/s command, with no fall in 4 runs;
  - but its knee reaches about 17 rad/s, above the curve's zero-torque speed of about 12.17 rad/s.
- **Official score:** the only organizer score for a model from this branch is 3.7 m/s on the 6 Nov public leaderboard,
  for an inherited Phase 3 model.

**Main contribution.** The test-time mirror wrapper. It is the one controlled comparison on the branch: the same weights,
the same 70-run suite. It removed all 4 falls and the 42–78° flat heading drift at no speed cost.

---

## 1. Task and evaluation

**Robot and interface.**
- Each leg has hip, thigh and calf position targets (scale 0.125 / 0.25 / 0.25 rad per action unit) plus a wheel
  velocity target (5 rad/s per unit, clipped to ±45 rad/s). 16 actions at 50 Hz.
- Wheel radius is R = 0.086 m. The free-spinning rolling limit is 40 rad/s·R = **3.44 m/s** on this branch. Other team
  documents use 45 rad/s·R = 3.87 m/s.
- The policy is blind. Each 60-value frame holds: command (3), base angular rate (3), projected gravity (3), joint
  positions (16), joint velocities (16), last action (16) and base-pose command (3).
- This branch uses a history of 24 frames: 1,440 inputs from Phase 4 onward.

**Competition objective** (problem statement).
- Score: 25 % hidden simulation, 60 % real 100 m dash (two attempts), 5 % novelty talk, 10 % report.
- The policy should be fast first, then:
  - low cost of transport (CoT);
  - track low-speed commands and keep yaw control at speed;
  - no falls (70° pitch or roll) and no self-collision;
  - carry 10 kg with the COM shifted ±7 cm in x/y and +14 cm in z;
  - recover from a 250 N × 0.1 s push;
  - transfer from simulation to the real robot, and run onboard within a Raspberry-Pi-class compute budget.

**Leg motor laws.** These must not be mixed.

| Law | Motoring torque limit | Braking | Used by |
|---|---|---|---|
| **L0** legacy linear | 40 N·m falling linearly to 0 at 19.03 rad/s (knee: 80 N·m at 0, zero at 9.52 rad/s) | full torque at any speed | all training on this branch; older sweep; 70-run sprint |
| **L1** measured, full braking | min(38.71, 53.34 − 0.9759\|ω\| − 0.04997ω²) N·m, zero at 24.3 rad/s (knee ×2 torque, ½ speed) | full plateau at any speed | "latest" sweep (23 Nov) |
| **L2** measured, flipped braking | as L1 | braking limited by the same curve, flipped | the judges' final ruling (29 Nov); this report's re-check |

**Evaluation protocols.** All are team simulations in MuJoCo using the official robot model. None of them is an
organizer score.

| Protocol | What it is | Command | Pass rule / metrics |
|---|---|---|---|
| **S70**: 70-run terrain sprint (teammate tool, 12 Nov) | flat at 4 / 5 / 6 / 6.5 m/s, plus 11 terrains × 2 difficulties × 3 seeds at 6 m/s; 100 m from standing; time limit 53.6 s at 6 m/s; no heading help, payload, noise or latency; L0 | 6 m/s stick | "fell" = ≥70° tilt; trunk contact and stalls counted separately; average speed over 100 m from standing; "top" = best 1 s mean; heading = net change start→end |
| **SW114**: scenario sweep, older | 114 runs: A dash (4), B control (11), C payload 10/15/20/25 kg × COM positions (28), D pushes (23), E terrain ≤ 10 cm (18), F friction (10), G latency / noise / gains / torque (11), H stacked (9); `--heading-hold line`; L0 | deploy limit (9.5 m/s) | pass = no fall, no self-collision, completed. "Held" = highest speed kept for 0.5 s. 100 m time = one flat dash |
| **SW107** | SW114 minus the seven 25 kg runs (team decision, 24 Nov) | same | same |
| **SW107-latest** | SW107 on a teammate's evaluator of 23 Nov; L1 | same | adds "push recovered within 4 s" and "never left the track" |
| **FL**: final-law dash (this report) | flat 100 m from standing, heading hold off, L2, with or without sensor noise | 6 and 7 m/s (submission: 4 m/s) | completion, held speed, knee speed, joint stop margin, self-contact |

---

## 2. Related work and method

**Inherited baseline.** The xTerra starter provides a Phase 1 PPO task (rsl_rl), an MLP actor, a speed curriculum capped
at 1 m/s, and a MuJoCo sim-to-sim evaluator. Before the branch author's first commit (5 Nov), a teammate added the
following. These are shared with other team branches and are **not** this branch's contribution.
- Phase 2: a concurrent velocity estimator after Zhou et al. [4] (concept from Ji et al. [22]), and tracking-gated speed
  and terrain curricula.
- Phase 3:
  - an AER-style energy term [13];
  - CTBC-style contact-triggered stair stepping [10];
  - sideways gait rewards and a skid-steer nominal wheel-speed feed-forward [6];
  - payload and push domain randomisation;
  - yaw-moment randomisation.
- Submissions: `model_4299`, then `model_7299`, the stair climber, which scored 3.7 m/s on the 6 Nov public board.

**Pipeline of the branch.**

```
 Phase 3 policy (inherited model_7299)
   │ warm start (latent columns zero → identical at it 0)
   ▼
 Phase 4/5 TEACHER  ── privileged inputs: critic state, payload mass/COM, wheel friction, push and yaw wrench, height scan
   │ DAgger distillation (β 0.5→0) of actions + latent
   ▼
 BLIND STUDENT ── 24-frame Conv1d history encoder → ẑ, velocity estimate v̂, MLP head, wheel feed-forward
   │ PPO fine-tune (behaviour-cloning pull 0.5→0, mirror augmentation)        → submitted model_3999 (6 Nov)
   ▼
 Phase 7–8 single-stage adaptive policy: CaT, extrinsics regression from history, gait clock, trot imitation→relaxation
   │                                                                          → p8_4400 (11–13 Nov)
   ├─► TEST-TIME MIRROR WRAPPER  ½[f(s, φ) + M_a f(M_s s, φ+π)]                → p8_4400_mirror (no training)
   │        ├─► Phase 10: mirror trained in, leg-propulsion rewards           → p10_400 (side branch)
   │        └─► Phase 13 (evaluator wheels, competition terrain)              → p13_3500
   │              → Phase 14 (curbs, stacked payload, stance terms)           → p14_1500
   │              → Phase 15 (stance CaT, blocks, sweep payload, leg drive ≥3.8 m/s) → p15_1000 / p15_1500
   │              → Phase 16 (leg drive ≥3.3 m/s, 10 cm / 20 kg caps), parent p15_1000 → p16_1000
   ▼
 Deployed artifact: one TorchScript file, 1,440 inputs → 16 actions; gait clock held as internal state with reset()
```

**What the deployed student can and cannot infer** (from its observations: App. §4).
- *Body velocity:* mostly yes. The estimator regresses it from history while the wheels grip.
- *Payload mass and COM:* partly. It shows up as steady joint offsets and pitch bias, over a 0.48 s window.
- *Pushes:* only after they happen.
- *A constant yaw moment:* slowly, through persistent yaw error.
- *Wheel friction:* only when the wheels slip.
- *Contact forces:* weakly, through PD tracking error.
- *Terrain height:* not at all. The policy is blind and reacts only after contact.

**Influences adopted by the branch author.** Bibliographic details are in References; usage is in App. §7.
- Teacher–student distillation with privileged information, in the style of Lee et al. [23], plus DAgger [5].
- Mirror data augmentation [3].
- Constraints as Terminations (CaT) [2].
- Imitation-then-relaxation of a gait reference, as in IRRL [24].
- "Extrinsics" regression from the history latent, in RMA vocabulary [25].
- A fall-adaptive behaviour-cloning weight. It is inspired by TGRL [26] but uses a different mechanism.

The equivariant averaging formula ½[f(s) + M_a f(M_s s)] came from a teammate's Phase 3 work. Hard-symmetric policies are
prior art [27, 28].

**Speed-scheduled propulsion.** The design used from Phase 5 onward:
- Above the wheels' rolling limit, the "beyond roll speed" reward pays the share of commanded speed above 3.2 m/s.
- Rolling-style gait penalties fade out between 3.0 and 3.4 m/s.
- The speed-curriculum exam switches from absolute to relative error.

Later phases moved the point where leg drive starts: 3.0 m/s (p14), 3.8 m/s (p15), 3.3 m/s (p16). The "beyond roll speed"
reward and the relative-error exam were later adopted by another team branch.

---

## 3. Training evolution

**Table 1. Timeline.**
- "Cap" is the training command ceiling, not the speed attained.
- All training used motor law L0. Phase 13 onward used evaluator-matched wheel contact (condim 6 with rolling resistance);
  earlier phases trained with condim 3 and μ 0.6.

| Date | Commit | Stage / run (parent) | Hypothesis → intervention | Evaluation → result | Decision |
|---|---|---|---|---|---|
| 1–2 Nov | 7f3f6fb, 091b9df | xTerra starter | — | 1.0 m/s cap; no lateral or yaw tracking | replace |
| 3 Nov | acb50e1, a2559bc | P2 `model_3500` (teammate; from scratch) | estimator and honest curricula help a blind policy | test suite: 3.55 m/s flat; cannot climb 8 cm stairs | base for P3 |
| 3–4 Nov | 74b304e, 9e5ce5d, 4f67679 | P3 `model_4299` → `model_7299` (teammate) | energy, stairs (contact-triggered), feed-forward | 7299 climbs 20 steps of 8–10 cm in sim-to-sim. +0.09 rad/s left yaw drift | **submitted; 3.7 m/s on the 6 Nov board** |
| 5 Nov | 0cf2df6 | P4 teacher 2999 → student → fine-tune 3999 (7299) | a privileged teacher plus longer history makes a better blind student | team proxy: 30.9 s per 100 m. Course finishes 10/15 vs 5/15 for 7299 | capped by the 4 m/s ceiling → P5 |
| 5–6 Nov | 5e2fa7a, 2dcdfce | P5 teacher 5998 → student 2499 → fine-tune 3999 | gait penalties block leg push above 3.44 m/s → ceiling 6, relative-error exam, `beyond_roll_speed` | proxy: student 25.3 s / 4.08 m/s; fine-tune 26.4 s / 3.92 m/s. Training cap 5.7 against about 3.9 m/s attained | **fine-tune submitted on the branch** (cap 4 m/s) |
| 6–7 Nov | 0d1edca | P6 / P6b per-terrain speed grid, ramped reference, adaptive BC | the fleet-wide speed cap ran ahead of actual speed | docs only: P6b 4.34 m/s at a 4.3 cap | switch proposed, never made |
| 7–11 Nov | *no commits* | P7 (CaT, extrinsics, actuator randomisation), P7b (gait clock) | — | known only from module names in the P8 configs | — |
| 11–13 Nov | e01e851 | **P8 `p8_4400`** (initialisation unknown) | trot reference with stance sweep, then relaxed; straight-line hold; 13 terrains × 4 speed bins | S70: 4 falls, flat 4.48 m/s average, 42–78° heading drift | wrap with mirror |
| 13 Nov | e01e851, 39f9f5b | **`p8_4400_mirror`** (same weights) | test-time symmetrisation removes drift | **S70: 0 falls, 0–1° flat drift, same speed** | parent of all later phases |
| 12–13 Nov | e01e851 | P10 `p10_400` (p8_4400; 400 of 4000 iterations) | train the mirror in, plus four leg-propulsion rewards | S70: flat 4.73 m/s (+5 %), but 3 falls; off the strip in 20 vs 12 runs | side branch, not continued |
| 13–21 Nov | *no commits* | P11 / P12 | — | P12 from scratch "stalled at about 3.5–4 m/s" (card) | warm-start from p8_mirror instead |
| 22 Nov | e08acad | **P13 `p13_3500`** (p8_4400_mirror) | evaluator wheels and competition terrain → about 11 new terms, gait clock up to 5.2 Hz | SW114 102 (SW107 97); **5.80 m/s held, 18.29 s** | fastest on the sweep |
| 23 Nov | 9cc3bb3 | **P14 `p14_1500`** (p13_3500) | curbs, stacked payload, stance-width and ride-height terms | SW114 105 (SW107 99). 10 cm step 0/3 → 3/3. 5.75 m/s, 18.49 s. Stance terms "paid, not obeyed" | penalties → constraints |
| 23–24 Nov | 6e99682 | **P15 `p15_1500`** (p14_1500) | organizer review (23 Nov): keep the stance → CaT on hip angle, axle position and track gap; blocks; whole-robot payload; leg drive from 3.8 m/s | **SW114 107** (SW107 100). 5.43 m/s, 19.86 s. Self-collision runs 6 → 3 | robust but slower |
| 24–25 Nov | 6e99682 | **P16 `p16_1000`** (**`p15_1000`**, not packaged) | renew leg drive from 3.3 m/s; front-axle average; 10 cm / 20 kg caps; sprint-heavy terrain until iteration 1500 | SW107 100 (5.54 m/s, 19.01 s); SW107-latest 95 vs 96 for p15_1500 | latest packaged model; later checkpoints rejected (§5.3) |
| 27–29 Nov | workspace only | P16d `model_1600` (first trained on the measured curve); P16g/h (teammate PDF) | — | P16d under L2: 4.94 m/s held, 21.2 s | outside git; not audited |

![Speed–robustness trade-off](figures/fig1_sweep_tradeoff.png)

*Figure 1. Scenarios passed out of 107 against the flat 100 m time, for the Phase 8–16 checkpoints on the team scenario
sweep. The command is the 9.5 m/s deploy limit (9.0 m/s for p8_mirror, which is outside its training range), with
line-following heading hold on. Blue circles use the older evaluator: legacy linear motor law, full braking. Orange
squares use the 23 Nov evaluator: measured motoring curve, full braking, plus push-recovery and stay-on-track rules. Each
point is one sweep, with one run per deterministic case and 3 seeds for random cases. The line joins the older-evaluator
points in training order.*

**Turning points.**
1. **P5: raising the ceiling was not enough.** The speed above the rolling limit had to be paid for. The training cap
   then ran about 1.4 m/s ahead of the attained speed, which motivated the per-terrain grid of P6.
2. **P8 + mirror wrapper:** a clocked trot gave the most stable policy so far. Its residual asymmetry, a 42–78° heading
   drift on flat, was removed at inference without retraining.
3. **P13: the speed jump coincided with training on the evaluator's own wheel contact and the competition terrain.** The
   flat dash went from 22.3 s (p8_mirror at 6 m/s) to 18.3 s. The phase bundled about 15 changes, so the gain cannot be
   attributed.
4. **P14 → P15: soft stance penalties were ignored** (the stance width fell to 0.124 m against a 0.18 m target). Hard
   constraints held the stance but cost 0.32 m/s.
5. **P16: moving leg drive earlier recovered part of the speed.** When the full terrain mix returned, the policy "gave up
   leg push for stability", so only an early checkpoint was usable.

---

## 4. Results

### 4.1 Mirror wrapper and Phase 10 on S70 (all 70 runs, legacy motor law, recomputed from the CSVs)

| Metric | `p8_4400` | **`p8_4400_mirror`** | `p10_400` |
|---|---|---|---|
| Training | 4400 iterations | none (wrapper only) | +400 iterations from p8_4400 |
| Fell (≥ 70°) | 4 | **0** | 3 |
| Any failure (fell, trunk contact or not finished) | 12/70 (17.1 %) | **8/70 (11.4 %)** | 11/70 (15.7 %) |
| Finished 100 m | 60 | 64 | 62 |
| Terrain runs leaving the strip (on-strip fraction under 0.8) | 15 | **12** | 20 |
| Flat at 6 m/s: average / best 1 s / time | 4.48 / 4.88 m/s / 22.3 s | 4.49 / 4.78 / 22.3 s | **4.73 / 5.02 / 21.1 s** |
| Flat heading change at 4 / 5 / 6 / 6.5 m/s | −78 / −61 / −48 / −42° | **0 / 1 / 0 / −1°** | 0 / 1 / −1 / −2° |
| Heading change, all runs: mean / max | 25° / 120° | 13° / 95° | 13° / 137° |
| Terrain types where it is fastest of the three | 2 | 0 | **10 of 12** |

**Mirror vs plain policy.** This is the branch's only same-weights comparison:
- falls drop by 4 (4 → 0);
- the failure rate drops by 5.7 percentage points (pp);
- flat speed is unchanged;
- the flat-dash trajectory becomes straight.

Across all 70 paired runs the wrapper is slightly slower, by −0.09 m/s, because the plain policy wins on side slope and
steps.

**Phase 10 vs mirror.** This comparison bundles five changes:
- +0.24 m/s flat average (+5.3 %) and faster on 11 of 12 terrain types;
- 3 more falls, +4.3 pp failures, and 8 more runs leaving the strip.

Phase 10's checkpoint was picked from 7 candidates on this same suite, one run per case.

**Caveats.**
- The suite never resets the policy's internal gait clock between runs, so each run's starting phase is uncontrolled.
- Training wheels (condim 3) differed from evaluation wheels (condim 6 with rolling friction).

### 4.2 Phases 13–16 on the scenario sweep (all counts recomputed from raw CSVs; App. §5)

| Checkpoint | SW114 | SW107 | SW107-latest | Flat held (m/s) | 100 m (s) | Falls (/114) | Self-collision runs (/114) |
|---|---|---|---|---|---|---|---|
| p8_4400_mirror (9.0 cmd) | 98 | 93 | — | 3.16 | 32.53 | 7 | 3 |
| p13_3500 | 102 | 97 | — | **5.80** | **18.29** | 8 | 6 |
| p14_1500 | 105 | 99 | — | 5.75 | 18.49 | 9 | 6 |
| p15_1500 | **107** | **100** | **96** | 5.43 (latest 5.59) | 19.86 (latest 19.14) | 7 (latest 5) | 3 |
| p15_1000 (Phase 16 parent; card only, no CSV) | 107 | 101 | 94 | 5.26 (latest 5.38) | 20.0 (latest 19.6) | — | — |
| p16_1000 | 105 | **100** | 95 | 5.54 (latest **5.67**) | 19.01 (latest **18.58**) | 7 | 3 |

**Gains between consecutive phases** (older sweep, n = 107 unless stated).

| Step | Pass rate | Held speed | 100 m time | What moved |
|---|---|---|---|---|
| p13 → p14 | 97 → 99 (+1.9 pp); SW114 +2.6 pp | 5.80 → 5.75 (−0.9 %) | +0.20 s | 10 cm step 0/3 → 3/3; payload 26 → 27 of 28 |
| p14 → p15 | 99 → 100 (+0.9 pp); SW114 105 → 107 (+1.8 pp) | 5.75 → 5.43 (**−0.32, −5.6 %**) | **+1.37 s (+7.4 %)** | payload 28/28; terrain 16 → 17 of 18; self-collision runs 6 → 3 |
| p15_1500 → p16_1000 | 100 → 100 (0 pp) | 5.43 → 5.54 (+2.0 %) | −0.85 s | faster in every group |
| p15_1500 → p16_1000, latest | 96 → 95 (−0.9 pp) | 5.59 → 5.67 (+1.4 %) | −0.56 s (−2.9 %) | see below |
| **Actual parent** p15_1000 → p16_1000 (card numbers for the parent) | 101 → 100 (−0.9 pp); latest 94 → 95 (+0.9 pp) | 5.26 → 5.54 (+5.3 %); latest 5.38 → 5.67 | −1.0 s; latest −1.0 s | — |

**Phase 16 against Phase 15 on the latest evaluator.**
- Phase 16 recovers one push run (3 push failures vs 4) and passes `stack_flat` seed 2.
- It loses `max_three` seed 0 and two `blocks_10cm` runs, all by leaving the track.
- Net: one pass fewer for 0.08 m/s and 0.56 s gained.
- Neither model passes any stacked case on uneven ground or bars (0/6). The push-recovery rule fails 4 and 3 of the
  half-speed push runs.

**Bundling.** No phase isolates a single idea. Every phase changed several reward terms, curricula and terrain at once,
with one training seed. The step fix in p14 is most plausibly from adding curbs to training, but this is not isolated.

**Variance.** Checkpoints within one run ranged from 57 to 105 of 114 (Phase 14). The 1–3 pass differences between the
selected checkpoints are therefore within run-to-run noise.

**Other recorded measures.**
- CoT on the flat dash, latest evaluator: 0.61 (p15) and 0.62 (p16).
- Wheels exceed 40 rad/s for 43–59 % of the dash.
- Posture and yaw tables appear only in the cards; there is no raw data behind them.

### 4.3 Re-check under the judges' final motor law (FL, this report; L2, heading hold off, flat 100 m)

| Checkpoint | L0 at 6 m/s: held / time | **L2 at 6 m/s: held / time** | L2 at 7 m/s | L2 + sensor noise at 6 m/s, 3 seeds | Knee peak under L2 (zero-torque about 12.17 rad/s) | Knee past its stop |
|---|---|---|---|---|---|---|
| p8_4400_mirror | 4.75 / 22.32 s | 4.69 / 22.59 s | 4.57 / 23.28 s | 4.66–4.69 / 22.61–22.88 s | **11.6** | 0.03 rad |
| p10_400 | 4.98 / 21.14 | 4.92 / 21.39 | 4.80 / 22.10 | 4.89–4.93 / 21.49–21.65 | **11.7** | 0.04 rad |
| p13_3500 | 5.94 / 17.95 | 6.32 / 17.08 | 6.38 / 16.82 | 6.24–6.29 / 17.15–17.35 | 16.9–18.0 | 0.11–0.13 rad |
| **p14_1500** | 6.05 / 17.78 | **6.38 / 16.87** | **6.42 / 16.73** | 6.34–6.36 / **17.02–17.12** | 16.3–17.5 | 0.12–0.13 rad |
| p15_1500 | 5.19 / 20.13 | 5.35 / 19.52 | 5.72 / 18.73 | 5.33–5.42 / 19.51–19.66 | 14.4–14.9 | 0.11 rad |
| p16_1000 | 5.54 / 18.95 | 5.70 / 18.51 | 5.87 / 18.13 | 5.69–5.70 / 18.52–18.60 | 15.1–16.2 | 0.11–0.12 rad |
| Submitted `model_3999` (at 4 m/s) | 3.84 / 26.69 | 3.85 / 26.81 | — | 3.86–3.88 / 26.56–27.62 | **9.7** | ≤ 0.01 rad |

**Under the final law:**
- **No falls and no self-contact** in any of the 41 runs.
- The **ranking from the sweep holds**: p14 ≳ p13 > p16 > p15.
- The measured motoring curve makes every Phase 13–16 policy faster than the linear law did, because the linear law's
  torque collapsed at high joint speed.
- Their knees run 2–6 rad/s above the measured curve's zero-torque speed. Under the team's own motor-limit criterion they
  are not feasible on hardware.
- Only p8_mirror, p10 and the submitted model keep the knee inside its envelope, and those three are the slowest.
- The submitted model also **drifts 10–25 m sideways over 100 m** without heading assistance.

### 4.4 Best checkpoint per objective

| Objective | Best | Protocol and constraints | Status |
|---|---|---|---|
| Flat sprint speed | p13_3500: 5.80 m/s held (L0 sweep). p14_1500: 6.38–6.42 m/s held (L2 dash) | single flat dash; L2 knee above its envelope | evaluated |
| 100 m time | p14_1500: 16.87 s (L2, 6 m/s); 17.02–17.12 s with noise (3 seeds) | flat only, no heading hold | evaluated (this report) |
| Robustness | p15_1500: 107/114 and 100/107 (L0); 96/107 (L1, latest rules) | heading hold on; single sweep | evaluated |
| Deployment readiness | **none established.** Only three models keep the knee inside the final-law envelope: p8_mirror (4.7 m/s, 0 falls on S70), p10 and the submitted model. No branch model has been run on hardware | — | — |
| Submitted on the branch | `model_3999` (Phase 5 student fine-tune, 6 Nov, cap 4 m/s) | — | submitted; no score found |
| Officially scored | inherited `model_7299`: 3.7 m/s (6 Nov board; the team's own transcription) | board metric not disclosed | organizer |

There is no common optimum. Speed peaks at p13/p14, robustness at p15, and motor feasibility at the slower Phase 8–10
policies. The newest checkpoint, p16_1000, sits in the middle: tied on SW107, faster than p15, but one pass behind on the
latest evaluator.

---

## 5. Negative results, regressions and selection

1. **The stair logic does not help at dash speed.** The inherited contact-triggered stepping made 20-step climbs
   possible at 1.5 m/s. At a 6 m/s stick, p8_mirror finished 0 of 6 stair runs and p10 1 of 6.
2. **Phase 10 traded robustness for speed.** It had 3 falls and more runs off the strip, and it was not continued.
3. **Phase 12 from scratch stalled at about 3.5–4 m/s** (card claim). The line restarted from p8_mirror.
4. **Rejected checkpoints:**
   - Phase 13: after 4500 iterations self-collision grew (5999: 91/114).
   - Phase 14: 2000 scored 57/114.
   - Phase 16: 2500, 2600 and 3800 scored 71, 93 and 97 of 107. Their reported causes: leg push abandoned once the full
     terrain mix arrived, hip angle drift, and falls (8.8 → 12.5 %) and self-collision terminations rising during
     training.
   - In every case only the selected checkpoint has a committed CSV.
5. **Selection on the test set.** Every phase chose its checkpoint by the same single-seed suite it reports. Phase 10
   screened 7 checkpoints on S70.
6. **Heading hold.** All sweeps on this branch used line-following heading hold, although the organizers stated that the
   hidden simulation has no heading controller. The FL re-check without it finished every flat dash, but sideways drift
   was 0.1–13 m for Phases 13–16 and 10–25 m for the submitted model.

---

## 6. Contributions and limitations

**Contributions**, with the closest prior work.

1. **Training-free test-time symmetrisation with a mirrored gait clock** (branch author).
   - *Inherited:* hard-symmetric policies by output averaging [27, 28]; half-cycle phase mirroring for symmetric gaits [27].
   - *New here:* applying the averaging after training to a policy trained only with augmentation. The clock is mirrored
     by a half-period shift, which is valid for the trot reference and would be wrong for a bound. Everything ships in one
     stateful TorchScript file that keeps the organizers' input contract.
   - *Evidence:* the same weights on the same 70 runs: falls 4 → 0, flat heading drift 42–78° → 0–1°, speed unchanged.
     Single checkpoint, legacy motor law.
   - *Claim:* a useful empirical finding and engineering method, not a new symmetry theory.
2. **Speed-scheduled hand-over of propulsion from wheels to legs** (branch author, with terms from teammates).
   - The rewards that pay leg drive, the penalties that relax, the stance constraints and the exam mode are all keyed to
     the commanded speed relative to the wheels' rolling limit.
   - The onset was tuned 3.0 → 3.8 → 3.3 m/s across Phases 14–16, trading about 0.1–0.3 m/s of held speed for
     constraint satisfaction.
   - *Closest work:* HOUND's actuator-limited legged running [1], skating with passive wheels [30], and wheeled-legged
     RL that switches between driving and walking [21, 29]. None targets speed above the wheel limit.
   - *Evidence:* bundled before/after results, single seeds.
   - Its `beyond_roll_speed` reward and relative-error exam were adopted by another team line.
3. **Teacher–student distillation for a wheeled quadruped** under a stateless 24-frame contract, with a fall-adaptive
   behaviour-cloning weight. The method follows [23, 5]; the weighting heuristic is the branch's own. It produced the
   branch's submitted model.
4. **Stair-contact logic.** This is not the branch author's work: it came from a teammate. It adapts CTBC [10] to a
   quadruped:
   - the trigger is a hidden reward signal only;
   - a force-ratio trigger with a stall gate;
   - leader and follower legs within each axle pair, with release on landing.

   There is one bundled before/after result and no benefit at dash speed.

**Limitations.**
- No ablations, except the mirror wrapper.
- One training seed per phase. Single-run sweeps, selected on the test set.
- The training code for Phases 7–16 and both evaluators are absent from the branch, so results cannot be reproduced from
  the branch alone (App. §8).
- **Motor feasibility:** every fast policy trained under the legacy law and over-speeds the knee under the final law.
  The first measured-curve training (P16d, 27 Nov) is outside git and is slower (4.94 m/s).
- **Transfer to real hardware:** no evidence. No hardware run of any model exists. The latency and noise sweep cases
  (group G, 11/11 for every Phase 13–16 checkpoint) are the only simulated transfer evidence. Onboard timing was not
  measured for these 1,440-input models.
- **Branch vs team submission:** the branch's `submission/` was never updated past the Phase 5 model. The team's
  21 Nov leaderboard entry came from a different branch.

---

## 7. Conclusion

Over three weeks the branch took a rolling, stair-climbing policy (3.7 m/s on the public board) to a gaited, symmetric
policy. That policy ran a flat 100 m in 18.3 s and passed up to 107 of 114 robustness scenarios in team simulation.
Under the judges' final motor law, the same family covers 100 m in 16.9–17.1 s, but at knee speeds the real actuator
cannot deliver. The defensible contributions are:
- a measured, training-free symmetry fix;
- a documented speed-scheduled propulsion design.

Against the competition objective, the branch has not yet produced a checkpoint that is fast, robust and motor-feasible
at the same time. Its submitted model remains the 6 Nov Phase 5 student.

---

## References

Verified against primary sources on 29 Nov 2026. [1]–[13] and [22] are shared with the team's other reports. [21]–[30]
include related work found during this audit, marked **(related)**.

1. Y.-H. Shin, T.-G. Song, G. Ji, H.-W. Park, "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion," arXiv:2312.17507, 2023; IEEE Robotics & Automation Magazine, 2025. **(related)**
2. E. Chane-Sane et al., "CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning," IEEE/RSJ IROS, 2024. DOI 10.1109/IROS58592.2024.10802334.
3. M. Mittal, N. Rudin, V. Klemm, A. Allshire, M. Hutter, "Symmetry Considerations for Learning Task Symmetric Robot Policies," IEEE ICRA, 2024. arXiv:2403.04359.
4. S. Zhou, S. Liu, R. Wang, "Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains," IEEE/RSJ IROS, 2025. DOI 10.1109/IROS60139.2025.11247698.
5. S. Ross, G. Gordon, D. Bagnell, "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning," AISTATS, PMLR 15, 2011.
6. X. Yang et al., "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection," IEEE/RSJ IROS, 2025. DOI 10.1109/IROS60139.2025.11246912.
10. R. Li et al., "CTBC: Contact-Triggered Blind Climbing for Wheeled Bipedal Robots with Instruction Learning and Reinforcement Learning," arXiv:2509.02986, 2025 (venue unconfirmed).
13. B. Liang, L. Sun, X. Zhu, B. Zhang, Z. Xiong, Y. Wang, C. Li, K. Sreenath, M. Tomizuka, "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion," IEEE ICRA, 2025. arXiv:2403.20001. (AER adds its energy term to the motion reward. The team multiplies it by a tracking kernel.)
21. J. Lee, M. Bjelonic et al., "Learning Robust Autonomous Navigation and Locomotion for Wheeled-Legged Robots," Science Robotics 9(89), 2024. DOI 10.1126/scirobotics.adi9641. **(related)**
22. G. Ji, J. Mun, H. Kim, J. Hwangbo, "Concurrent Training of a Control Policy and a State Estimator for Dynamic and Robust Legged Locomotion," IEEE RA-L 7(2), 2022. DOI 10.1109/LRA.2022.3151396. **(related)**
23. J. Lee, J. Hwangbo, L. Wellhausen, V. Koltun, M. Hutter, "Learning quadrupedal locomotion over challenging terrain," Science Robotics 5(47), 2020. DOI 10.1126/scirobotics.abc5986. **(related; the template behind Phase 4)**
24. Y. Jin et al., "High-speed quadrupedal locomotion by imitation-relaxation reinforcement learning," Nature Machine Intelligence 4, 2022. DOI 10.1038/s42256-022-00576-3.
25. A. Kumar, Z. Fu, D. Pathak, J. Malik, "RMA: Rapid Motor Adaptation for Legged Robots," RSS, 2021. **(related)**
26. I. Shenfeld, Z.-W. Hong, A. Tamar, P. Agrawal, "TGRL: An Algorithm for Teacher Guided Reinforcement Learning," ICML, PMLR 202, 2023.
27. F. Abdolhosseini, H. Y. Ling, Z. Xie, X. B. Peng, M. van de Panne, "On Learning Symmetric Locomotion," ACM SIGGRAPH MIG, 2019. **(related)**
28. Z. Su et al., "Leveraging Symmetry in RL-based Legged Locomotion Control," IEEE/RSJ IROS, 2024. DOI 10.1109/IROS58592.2024.10802439. **(related)**
29. Z. Song et al., "A Reconfigured Wheel-Legged Robot for Enhanced Steering and Adaptability," IEEE RA-L 11(6), 2026. DOI 10.1109/LRA.2026.3688384. **(related)**
30. H. Wang, Z. Fang, J. Hanna, X. Xiong, "Efficient and Versatile Quadrupedal Skating: Optimal Co-design via Reinforcement Learning and Bayesian Optimization," arXiv:2603.18408, 2026. **(related)**

Software: mjlab and MuJoCo (Apache-2.0), rsl_rl 5.4.0 (BSD-3-Clause). Robot model and actuator data are by xTerra
Robotics. The numbering follows the team's shared reference list.
