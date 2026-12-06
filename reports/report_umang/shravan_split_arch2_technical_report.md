# Speed through the legs: the split-head VPIES ladder for the DHAV-Hy wheeled quadruped (branch `shravan_split_arch2`)

**Technical report, Inter IIT Tech Meet 15.0, xTerra Robotics problem statement.** Team 4389, 30 Nov 2026.

**Format.** The brief requires "a technical report on findings, experimentations, ablations, training setup, timeline of progress" but gives no template, length or format, so we write Markdown. Per the organizers' anonymity rule, no team member is named. Commit-level detail, run IDs, settings and commands are in `shravan_split_arch2_experiment_appendix.md`.

**Evidence labels.**
- **reported:** a value written by the team in a configuration docstring or progress note, under that note's evaluator.
- **swept:** recomputed by us from the raw per-case output of a team scenario sweep.
- **recomputed:** measured by us for this report (30 Nov).
- **n = 1:** a single-seed result.

Training-time command caps and evaluation speeds are always reported separately.

---

## 1. Abstract

**Task.** Train a blind reinforcement-learning (RL) policy that drives the 16-joint wheeled-legged quadruped DHAV-Hy as fast as possible over a 100 m dash from standing, without falls or self-collisions, robust to a 10 kg offset payload, 250 N pushes and about 10 cm terrain.

**Method.** `shravan_split_arch2` (21–28 Nov 2026) fine-tunes a split-head Variational Privileged Information Encoder as Scaffold (VPIES) actor. One path drives the wheels with a skid-steer feed-forward; the other drives the legs. The ladder of reward and curriculum stages (A–A11) runs on a single network with no architecture changes, followed by a terrain and turning ladder (B1–B3g). The stages were guided by mechanics measurements: speed = rim + leg sweep + slip.

**Strongest verified result.** Checkpoint A10 `model_200` (commit `5dd0594`) completes the flat 100 m in:
- **17.38 s at its native 5.8 m/s cap**, holding 6.08 m/s;
- **17.20 s at a 6.5 m/s cap override**, holding 6.20 m/s.

That is a 93-case team sweep (swept), linear motor law, no sensor noise, no heading assist, one seed. Re-run by us with sensor noise and the organizers' final motor law (measured curve, braking flipped), it runs 100 m in **16.92 ± 0.03 s** (3 seeds) at the 6.5 m/s cap. In the same runs its rear knee passes its joint stop (margin −0.12 rad) and reaches about 1.4× the knee's zero-torque speed. Its robustness is limited: 69 of 93 sweep cases at both caps, with 7 / 5 falls and 15 / 19 self-collision runs.

**Main contribution.** An empirical, mechanics-guided training ladder: measured speed decomposition, a curriculum that starts at the checkpoint's own speed, and a speed judge that ignores the launch. It took a split-head policy from 4.73 to 6.08–6.20 m/s held over five days with one network. Two findings are robust across stages: restarting speed caps on a warm start erases leg speed, and capping the swing shortens the stroke that produces speed.

---

## 2. Task and evaluation

### 2.1 Robot and competition requirements (official brief, `xTerra Robotics.pdf`)

- **Robot:** DHAV-Hy has 12 position-controlled leg joints (hip abduction, thigh, knee) and 4 velocity-controlled wheels.
- **Policy:** runs at 50 Hz on joint states and inertial measurement unit (IMU) data only (blind). It must be a single policy with no fall recovery, and run on Raspberry-Pi-class compute.
- **Robustness:** unknown friction; a payload on top shifting the centre of mass (COM) by ±7 cm in x/y and +14 cm in z; a 250 N lateral push for 0.1 s.
- **Failure:** 70° pitch or roll ends a run.
- **Scoring:** real 100 m dash 60%, hidden simulation evaluation 25%, technical report 10%, novelty presentation 5%. The brief lists forward speed as the main criterion, alongside cost of transport (CoT = P / (m g v)), low-speed tracking, yaw controllability, no falls, no self-collisions and the 10 kg payload.
- **Later clarifications** (team record `docs/judge_discord.md`): a single fall or self-collision fails a hidden-simulation case. Joints that reach their limits are derated on hardware. The final evaluation uses the measured leg torque–speed curve, with braking as that curve flipped (29 Nov).

### 2.2 Evaluations used here, and what each measures

| Evaluation | Measures | Conditions | Used for |
| --- | --- | --- | --- |
| Training curriculum (TensorBoard `cap/flat`) | Speed cap the curriculum grants on the flat column | Training randomization | Training progress only; it is **not** achieved speed |
| `eval_policy_dhav1w.py` flat runs (reported) | Steady speed at a command, 8 s per point, transient dropped | Clean MuJoCo, linear motor law | Stage-to-stage speed screening in the team's notes |
| Team 93-case scenario sweep (swept) | Survival: no fall, not stuck, no self-collision. Also logs held speed, peak speed, 100 m time | Groups A–H (dashes, controls, payload, pushes, terrain, friction, gains/latency, stacked); linear law, no noise, **heading hold off**, 10 kg payloads, one seed per case except some groups | Robustness of A10 |
| Branch sweep `eval_scenario_dhav1w.sh` @ `143ee7e` (reported) | Same structure | **Heading hold "line"** on dashes, payloads 10–25 kg | B-series checkpoints; **not comparable** with the team sweep |
| Protocol P-J (recomputed) | 100 m time, held and peak speed, joint margin, knee speed, falls and contacts | Measured leg curve, flipped braking, observation noise ×1, encoder bias 0.015 rad, heading hold off; 3 seeds on dashes | Re-test of A10 under the organizers' final law |

**Motor laws, kept distinct.**
- *Linear:* `deploy.yaml` / README law; hip and thigh 40 N·m falling to 0 at 19.03 rad/s, knee 80 N·m to 0 at 9.52 rad/s.
- *Measured, full braking:* dyno median curve when motoring, braking allowed at the 38.7 N·m plateau.
- *Measured, flipped braking:* the organizers' final law; knee zero torque at 12.15 rad/s in both directions.

**Knee overspeed** is always stated against the law in use. **Wheel command targets** (rad/s asked of the wheel loop) are distinguished from **measured wheel speed**.

---

## 3. Related work and method

### 3.1 Inherited baseline (before this branch)

The branch forks from the split-head VPIES line at `7c34011` (20 Nov). This fork point is shared by `deva-split-arch`, `shravan-split-arch` and `shravan-split-arch-new`. The inherited pieces:

| Inherited piece | First appearance | Source idea |
| --- | --- | --- |
| VPIES actor: short MLP and long causal-convolution history encoders plus a velocity estimator; the variational scaffold removed | `main` `0fff851` (5 Nov) | Ma et al., RA-L 2026 |
| Concurrent body-velocity estimator | `main` `4939e99` (5 Nov) | Zhou, Liu and Wang, IROS 2025 |
| Torque-compensated skid-steer wheel feed-forward | `deva` `8b7da45`, `e3793bd` (10–11 Nov) | Yang et al., IROS 2025 (Eq. 3) |
| Split-head VPIES: wheel path takes the forward command up to `split_cap` × R, leg path the rest; two estimators; mirror symmetry; `wheels_locked` flag | `deva-split-arch` `4147ca7` (16 Nov) | Team design |
| Stage 1 (wheels locked, legs learn to trot): `model_4500`. Stage 2 (wheels unlocked): `model_1500` | runs `phase1/2026-11-17_03-52-53`, `phase2/2026-11-18_13-34-29` | — |

**Why split the actor.** The wheels can roll the robot to only about 3.3 m/s, where the wheel motor's torque meets its losses near 38–40 rad/s at a 0.086 m radius. Faster running needs the stance legs to sweep the axles backward. A single head had to learn rolling and a sweeping stroke together; it topped out near 4.9 m/s (`deva` notes, reported).

The split gives each motor group its own job and inputs:
- The leg path never sees wheel columns, so its inputs do not jump when the wheels unlock.
- A legs-only gait learned with the wheels locked transfers into stage 2 under a strict checkpoint load.

**Baseline speed** (P2 `model_1500`, reported, clean MuJoCo, linear law):
- 4.96 m/s at a 5.0 command, 4.73 m/s at 5.5, 4.60 m/s steady at 4.5;
- 100 m in 22.1 s;
- body speed at 5 m/s = rim 2.57 + sweep 2.09 + slip 0.29 m/s.

### 3.2 The deployed actor

```mermaid
flowchart LR
  O["Observation: 60 values per frame, 50-frame history (3000 inputs)<br/>command 3, gyro 3, gravity 3, joint pos 16, joint vel 16, last action 16, pose cmd 3"] --> SPLIT{"Command split per frame<br/>v_wheels = sign(vx) min(abs(vx), 32 rad/s x 0.086 m = 2.75 m/s)<br/>v_legs = vx - v_wheels"}
  SPLIT --> WP["Wheel path (full frame, vx := v_wheels)<br/>short encoder 5 frames + long causal-conv encoder 50 frames<br/>+ body-velocity estimator"]
  SPLIT --> LP["Leg path (48 leg columns, vx := v_legs)<br/>short + long encoders<br/>+ leg-sweep estimator"]
  WP --> WH["Wheel head MLP 256-128-64: 4 residuals"]
  WH --> FF["+ skid-steer feed-forward with torque compensation<br/>soft target limit: knee 40, max 42 rad/s (A7 onward)"]
  LP --> LH["Leg head MLP 512-256-128: 12 joint targets"]
  FF --> A["16 actions at 50 Hz; mirror-averaged mean; TorchScript export"]
  LH --> A
```

*Figure 1. Split-head VPIES as deployed in A10 `model_200`. The wheel-target soft limit (identity to the "knee", smooth approach to the maximum) is the only actor change on this branch (A7, `b01663b`). Every other stage changes rewards, curriculum or the PPO algorithm, so every stage warm-starts under a strict load.*

**Model facts.**
- **Size:** 576,871 floating-point values in the A10 export, buffers included (counted by us). The team notes give 573,558 parameters for the same architecture.
- **Compute:** a same-architecture 50-frame checkpoint took 13.7 ms mean and 14.7 ms max per call on a Raspberry Pi 4B, paced at 50 Hz (team measurement, reported). A10 itself was not timed.

**Signals at training versus deployment.**
- The actor sees only the 60-value deploy frame.
- The critic additionally sees privileged state: true velocity, height scan, foot-terrain history and payload.
- The two estimators are trained by supervised regression on simulator ground truth and run inside the exported actor.
- The CaT termination probability (Section 3.3) lives in its own observation group that neither network nor `deploy.yaml` reads.

### 3.3 Training algorithm

- **PPO (proximal policy optimization)** from rsl-rl 5.4.0 with an adaptive-KL learning rate, plus a separate supervised Adam step for the estimators. A10 used plain `SplitVpiesPPO`: learning rate 1e-3, entropy 0.002, initial action std 0.5.
- **Constraints as Terminations (CaT)** (Chane-Sane et al., IROS 2024) is implemented on this branch (`split_vpies_cat_ppo.py`, `a8ae2cf`). It applies a violation probability δ as an expected soft termination: the positive part of the step reward and the positive part of the bootstrap are scaled by (1 − δ). The one change from the team's earlier CaT version is that negative futures are not cut, so a violation can never raise the return. CaT was active only in stages A, A2, A3 and A5, all of which were rejected (Section 4).
- **Environment:**
  - 8 s episodes on terrain columns: flat, uneven, blocks and hurdles; B-series adds potholes.
  - Randomization: payload, pushes, wheel friction 0.3–1.5, encoder bias, yaw moment, leg actuator delay of 1–4 physics steps (5–20 ms).
  - Training motor law: **linear** throughout the A series (A10's `env.yaml`: velocity limits 19.03 / 9.52 rad/s).
- **Speed curriculum:**
  - one speed cap per terrain column, raised by 0.1 m/s when the relative forward error near the cap is below 0.10;
  - lowered on large error or falls;
  - promotion of terrain rows once the cap reaches its ceiling.

---

## 4. Training evolution

### 4.1 Warm-start lineage

```mermaid
flowchart TD
  P2["P2 base model_1500<br/>18 Nov · 4.73 @5.5, 100 m 22.1 s"]:::base
  P2 --> A["A stroke · 21 Nov<br/>3.9-4.2 any cmd, 100 m 25-27 s"]:::bad
  A -->|model_2400| A2["A2 stroke 2 · 22 Nov<br/>cap 4.2 then 3.7"]:::bad
  P2 --> A3["A3 sweep · 23 Nov<br/>4.06 @4.5"]:::bad
  P2 --> A4["A4 launch · 23 Nov<br/>model_300: 5.45 @5.5, 100 m 19.68 s"]:::good
  A4 -->|model_300| A5["A5 cadence · 24 Nov<br/>4.88 @5.7"]:::bad
  A4 -->|model_300| A6["A6 legwork · 24 Nov<br/>model_900: 5.72 held @5.7"]:::good
  A6 -->|resume, model_1100| A7["A7 wheel room · 24 Nov<br/>model_200: ~5.85 held"]:::good
  A7 -->|model_200| A8["A8 landing · 25 Nov<br/>cap demoted 6.1 to 5.7"]:::mixed
  A7 -->|model_200| A8b["A8b settle 2.5 s · 25 Nov<br/>model_500: 5.91 held @6.0"]:::good
  A8b -->|model_500| A8c["A8c cap hold<br/>no run evidence found"]:::unk
  A8b -->|model_500| A9["A9 stride · 26 Nov<br/>800 it, stroke moved back, no gain"]:::bad
  A8b -->|model_500| A10["A10 sprint · 26 Nov<br/>model_200: 6.08 / 6.20 held, 69/93"]:::best
  A10 -->|model_200| A11["A11 rear stroke<br/>no result found"]:::unk
  A10 -->|model_200| B1["B1 terrain · 26-27 Nov<br/>model_300: 5.88 held, slid to 5.57"]:::mixed
  B1 -->|model_300| B1b["B1b relaxed · 27 Nov<br/>stopped ~it 105, falls rising"]:::bad
  B1 -->|model_300| B1c["B1c safe · 27 Nov<br/>model_600: 5.81 held"]:::mixed
  B1c -->|model_600| B2["B2 smooth · 27 Nov<br/>5.31-5.48 held, pitch 9.6-11.4 deg"]:::bad
  A10 -->|model_200| B3["B3 clean · 27 Nov<br/>yaw 0.19-0.24 of 1.0 @4.5"]:::mixed
  A10 -->|model_200| B3b["B3b lean<br/>no result found"]:::unk
  B3 -->|model_500| B3c["B3c yaw · 27-28 Nov<br/>model_100: 82/93 (branch sweep)"]:::good
  B3c -->|model_100| B3d["B3d turn ladder · 28 Nov<br/>ladder stuck at 3.0, falls"]:::bad
  B3c -->|model_100| B3e["B3e yaw gate · 28 Nov<br/>flat dash 6.00 to 5.0"]:::bad
  B3c -->|model_100| B3g["B3g steady · 28 Nov<br/>branch tip, no result"]:::unk
  classDef base fill:#eeeeee,stroke:#666
  classDef good fill:#d8ecff,stroke:#257de0
  classDef best fill:#257de0,stroke:#1757ac,color:#ffffff
  classDef bad fill:#fde2e2,stroke:#ec4647
  classDef mixed fill:#fff3d6,stroke:#d28e05
  classDef unk fill:#ffffff,stroke:#999999,stroke-dasharray: 4 3
```

*Figure 2. Warm-start lineage. Edges are the parent checkpoints recorded in each stage's configuration docstring; dates come from run IDs where recorded, otherwise from commit dates.*
- **Colours:** blue = kept, red = regressed or rejected, amber = mixed, dashed = implemented with no run evidence found.
- **Speeds in boxes:** held or steady evaluation speeds in m/s at the stated command, reported by the team. They are not training caps, and different boxes used different evaluators (Section 2.2).

### 4.2 Stage ledger

Commands and speeds are in m/s. "Cap" is the training curriculum cap. "Eval" is a MuJoCo evaluation speed (reported unless marked).

| Stage (commit) | Problem → hypothesis | Change | Parent | Training signal | Evaluation outcome | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| A stroke (`a8ae2cf`) | Speed is gait-limited: pendulum swing, wheels down only 19–23% of the time → force a longer, thigh-driven, grounded stroke | Flight pay capped (air 0.10 s, clearance 4 cm), stance duty floor, CaT on knee speed and same-side wheel gap, stance thigh power, touchdown rim matching, termination −500 | P2 1500 | Cap stuck at 4.7 for 1000 it | 3.9–4.2 at any command; 100 m 25–27 s; leg stroke 2.09 → 1.32 (knee folded in stance); wheel chatter faked contact | Rejected |
| A2 stroke 2 (`e4c8e07`) | Close A's exploits | Duty counts contact only after 30 ms; stance-stroke pay; wheel bounce penalty | A 2400 | Cap 4.2 at it 629, then 3.7 | — | Rejected |
| A3 sweep (`e4777d0`) | Keep P2's fast trot, pay sweep directly | Knee CaT and duty floor off, flight pay restored, `stance_sweep` +1.0 | P2 1500 | Cap 4.8 at it 756 | 4.06 at 4.5 (`model_800`) | Rejected. Lesson: warm starts that restart caps at 0.5 m/s spend hundreds of iterations at wheel-only speeds and lose leg speed |
| **A4 launch** (`0d20190`) | Start where the donor is; teach pickup | Caps start at the donor's level (flat 4.5); `stance_sweep` +2.0 with the braking check net of rolling friction; swing clearance cap 5 cm; launch speed-deficit penalty | P2 1500 | Cap 5.8 at it 316, 6.0 at it 1345 | `model_300`: 5.45 at 5.5; 100 m 19.68 s (from 22.1 s) | **Kept** (first past 5 m/s) |
| A5 cadence (`0bedfa6`) | A lighter, faster swing at the top | Swing capped 4 cm / 0.16 s, wider sweep window, hard rear-knee stop −2.0, CaT | A4 300 | Cap 5.9 | 4.88 at 5.7 (A4: 5.34) | Rejected. Capping the swing cut the stroke |
| **A6 legwork** (`f0ce862`) | The swing wastes work (knee pushes +49 W while thigh brakes −46 W) | Swing negative-work penalty −0.002/W; soft rear-knee guard −0.5; caps start 5.5 | A4 300 | Cap 6.0 at it 118, flat after | `model_900`: 5.72 at 6.0; held 5.72 at 5.7; 50 m 9.87 s; 0/64 push falls; thigh stance sweep +37% front, +48% rear | **Kept** |
| A7 wheel room (`b01663b`) | Wheel targets sit at the 40 rad/s soft limit | Soft limit 38/40 → 40/42 rad/s (the only actor change) | A6-resume 1100 | Cap frozen at 6.1 for 1000 it at rel_err 0.13–0.15 | `model_200`: ~5.85 held; 2.12 s to 90% of 5.8 | Kept as donor |
| A8 landing (`e24e250`) | Front stances brake on net 97% of the time; knee–thigh antagonism; knee close to trunk | Front stance braking, swing-overlap penalties, motor-operating-region penalty (Hound-style), wheel clearance, thigh back-stop, touchdown guards | A7 200 | Fall spike in the first ~13 it; cap demoted 6.1 → 5.7, rel_err 0.12 | Not recorded | Superseded by A8b |
| **A8b settle** (`52ebe15`) | The speed judge scored the launch: the 1.0 s settle missed the 2.12 s pickup, so the cap froze | Settle 1.0 → 2.5 s; flat start cap 5.8 | A7 200 | Cap 5.8 → 6.4 by it 254, then pinned at rel_err 0.12–0.14 | `model_500`: 5.91 held at 6.0; 4.06 strides/s, 1.45 m stride | **Kept**; parent of A9–A10 |
| A8c cap hold (`77a7337`) | Cap pinned above reachable speed teaches "run flat out on any high command" | Demote threshold 0.20 → 0.12; flat start 6.0 | A8b 500 | No run evidence found | — | Its code is the base of A9 and A10 |
| A9 stride (`77a7337`) | The extra speed of the team's faster gallop policy is stride, from unused thigh speed | Wider paid stroke window; front landing allowance 10 → 15 cm; ceiling 7.0; per-column cap floor | A8b 500 | 800 it | Stroke moved backward (front reach +8 → +6–7 cm) without lengthening | Not continued |
| **A10 sprint** (`5dd0594`) | Near the top, tracking pays ~0.07/s per 0.1 m/s while effort penalties cost ~1.23/s | `sprint_speed` +2.0 above 5 m/s; six effort penalties ×0.5 on commands ≥ 5.5 m/s; landing allowance 15 cm; flat start 5.8, ceiling 7.0, floors | A8b 500 | Run `2026-11-26_10-58-24` | `model_200`: 6.08 / 6.20 held (swept, Section 5) | **Selected** |
| A11 rear stroke (`cc7da86`) | A10 is less steady (pitch sd 0.64 vs 0.28 deg); a second rear touch splits stance | Rear sweep window 3 cm back; one touch per wheel per stride; diagonal stance matching | A10 200 | No run evidence found | — | Unresolved |
| B1 terrain (`3b56882`) | Obstacle caps held at 2.0/2.5 on every row; policy overshoots | Per-tile speed caps, potholes column, terrain-fall term, stride-averaged overspeed, slow lane | A10 200 | 1000 it; hard-row falls 25–48% from it ~330 | `model_300`: 50 m held 5.88 (best); flat 5.88 → 5.57 by it 999; yaw 0.72 of 1.0 rad/s at 2.5, 0.22 at 4.5 | Branch on 300 |
| B1b relaxed (`a9a0cd7`) | Promote rows on survival | Forward pay halved on terrain and in turns; survival promotion | B1 300 | Stopped ~it 105: hurdle falls 0.10 → 0.32 | — | Rejected |
| B1c safe (`d61c3c9`) | Rows climbed until falls balanced promotions | Per-row fall limits on promotion | B1 300 | — | `model_600`: 50 m held 5.81, peak 5.93; yaw 0.13–0.17 of 1.0 at 4.5 | Base of B2 |
| B2 smooth (`ffb8db9`) | Shaky trunk on terrain | Roll attitude, yaw/lateral bias tracking, splay, smoothing; terrain forward pay ×0.3 | B1c 600 | — | `model_100/200/300`: held 5.39 / 5.48 / 5.31; flat pitch peak 9.6–11.4° (B1c 4.2°); yaw 0.34–0.47 at 4.5×1.0 | Rejected for flat speed; recipe re-applied from A10 |
| B3 clean (`879db68`) | Keep A10's flat speed; smooth only inside rough zones | B2 recipe from A10 200; pay cut only in rough zones | A10 200 | Run `2026-11-27_17-48-19` | `model_100–599`: yaw 0.74–0.76 at 2.5×1.0, 0.19–0.24 at 4.5×1.0; `model_500` payload and stacked runs drift 106 / 172 m | Base of B3c |
| B3b lean (`a10c9cb`) | Too much flat in the fleet | Flat column 0.25 → 0.15 | A10 200 | No run evidence found | — | Unresolved |
| **B3c yaw** (`ec59952`) | The policy gives up turns to hold speed | Turn cap 3 → 6 m/s², 30% heading envs, forward pay ×clip(2/\|vx·wz\|, 0.25, 1) in turns, yaw pay at speed | B3 500 | Run `2026-11-27_21-14-13` | `model_100`: **82/93 "in spec", 2 falls** (branch sweep); yaw 0.92–0.96 at 2.5×1.5, 0.37–0.39 at 4.0×1.5, 0.16–0.18 at 6.0×1.0 | Best robustness reported; parent of B3d–B3g |
| B3d turn ladder (`398cd2d`) | Teach slowing into hard turns | Turn-ladder lane 25%; no sprint/launch bonus in hard turns | B3c 100 | Ladder stalled at 3.0 m/s from it 60 | Falls on blocks (`model_100`), mixed and step (`model_149`) | Rejected |
| B3e yaw gate (`001b35b`) | Forward pay in hard turns should require turning | Forward pay gated on yaw error; looser ladder | B3c 100 | Flat cap 6.0 → 5.5 floor | Flat dash 6.00 → 5.0 | Rejected |
| B3g steady (`ba902fc`) | 7 of 11 B3c sweep failures are 0.00–0.07 s wheel–wheel self-contacts | Self-contact charged from 1 N (−2); rough-ground pay gated on trunk steadiness; flat floor 6.0 | B3c 100 | Branch tip; no run evidence found | — | Unresolved |

### 4.3 Why the ladder moved the way it did

1. **Forcing the gait (A–A3).** The baseline's speed came from a pendulum-like swing with short stances. The first hypothesis was to force a longer, grounded stroke with constraints: a duty-cycle floor, flight caps and CaT on knee speed. Every such stage lost speed. The knee folded against the thigh, wheels chattered to fake contact, and warm starts that restarted caps at 0.5 m/s spent hundreds of iterations where wheels carry the robot.
2. **Removing what blocked speed (A4–A8b).** The stages that worked removed obstacles instead of imposing a gait:
   - start the curriculum at the checkpoint's own speed (A4);
   - charge only wasted swing work (A6);
   - give the wheel targets headroom (A7);
   - stop the speed judge from scoring the launch (A8b).
   
   Each was a single, mechanically motivated change, measured with the branch's mechanics tools (footfall, energy per joint group, swing power).
3. **Paying for speed (A10).** At about 5.9 m/s the reward gradient was flat: closing the last 0.24 m/s earned less than the extra effort penalties it cost. A10 paid speed above 5 m/s and halved six effort penalties on sprint commands only, which produced the largest single gain.
4. **Terrain and turning (B).** A10 failed stacked obstacles, 10 cm bars and steps, and offset payloads (heading drift). The B series traded flat speed for terrain and yaw in steps. Only B3c improved robustness on its own sweep. Its children either stalled (turn ladder) or lost flat speed (yaw gate), and the last stage (B3g) was committed without a recorded result.

---

## 5. Results and ablations

### 5.1 Speed progression along the kept lineage

All values are reported or swept, clean MuJoCo, linear motor law. They come from different tools, so comparisons across tools are indicative only.

| Checkpoint | Speed at command | Held at top (m/s) | 100 m / 50 m from standing | Tool, seeds |
| --- | --- | --- | --- | --- |
| P2 `model_1500` (baseline) | 4.73 at 5.5 | — | 100 m 22.1 s | `eval_policy` flat / scenario, n = 1 |
| A4 `model_300` | 5.45 at 5.5 | — | 100 m 19.68 s | same, n = 1 |
| A6 `model_900` | 5.72 at 6.0 | 5.72 (at 5.7) | 50 m 9.87 s | same, n = 1 |
| A8b `model_500` | — | 5.91 (at 6.0) | — | MuJoCo, steady window, n = 1 |
| **A10 `model_200`** | — | **6.08 (cap 5.8) / 6.20 (cap 6.5)** | **100 m 17.38 / 17.20 s** | team sweep, swept, n = 1 per case |

**Comparable change.** P2 → A10 on the 100 m from standing: 22.1 → 17.38 s at A10's native cap, a change of −4.72 s (−21.4% relative to 22.1 s).
- Both runs use the linear law, clean MuJoCo and a standing start.
- The P2 time is reported from the branch notes; its checkpoint is not available to re-run.

### 5.2 A10 `model_200`: verification of the reported figures

The team's notes report A10 at 69/93 under both caps, holding 6.08 / 6.20 m/s with 100 m times of 17.38 / 17.20 s. We recomputed every figure from the raw per-case `metrics.json` files.

**Team 93-case sweep** (linear law, no noise, heading hold off, one seed per case; groups A–H):

| Measure | Cap 5.8 (native `deploy.yaml`) | Cap 6.5 (override) | Change |
| --- | --- | --- | --- |
| Pass (survival) | 69/93 (74.2%) | 69/93 (74.2%) | 0 pp |
| Held speed on the flat dash (m/s) | 6.08 | 6.20 | +0.12 m/s (+2.0%) |
| Flat dash peak (m/s) | 6.22 | 6.34 | +0.12 |
| Flat 100 m (s) | 17.38 | 17.20 | −0.18 s (−1.0%) |
| Falls (runs) | 7 | 5 | −2 |
| Self-collision runs | 15 | 19 | +4 |
| Body-contact runs | 3 | 5 | +2 |
| Did not complete | 19 (12 stuck) | 14 (9 stuck) | −5 |

**What the equal pass counts conceal.** The two runs fail different cases:
- **Bars and steps:** at cap 6.5 the 10 cm bars and steps complete the 100 m with a brief self-collision, where at cap 5.8 they stalled or fell.
- **Latency:** the 20 ms latency case fails only at cap 6.5. The notes' "fails latency 20 and 30 ms" is true only at cap 6.5; at cap 5.8 only 30 ms fails.
- **Common failures:** both caps fail all 9 stacked cases (group H 0/9) and three 10 kg offset payloads (y ±7 cm and the corner, by drifting off course until stuck).

The faster cap trades stalls for contacts, which the hidden evaluation would also fail.

**Under the organizers' final motor law (protocol P-J, recomputed, 3 seeds on dashes).**

| Motor law | 100 m at cap 5.8 (s) | 100 m at cap 6.5 (s) | Held at cap 6.5 (m/s) | Min joint margin (rad) | Knee peak ÷ that law's zero-torque speed |
| --- | --- | --- | --- | --- | --- |
| Linear | 17.42 ± 0.07 | 17.21 ± 0.04 | 6.17–6.19 | −0.036 to −0.054 | 1.15–1.17 (vs 9.52 rad/s) |
| Measured, full braking | 17.26 ± 0.01 | 17.06 ± 0.04 | 6.24–6.28 | −0.072 to −0.102 | 1.22–1.25 (vs 12.15) |
| Measured, flipped braking (final) | 17.11 ± 0.02 | **16.92 ± 0.03** | 6.31–6.34 | −0.112 to −0.116 | 1.36–1.43 (vs 12.15) |

Values are mean ± sample SD over seeds 0–2.

- **Speed:** A10 is slightly faster under the measured curve, which gives the legs more torque at speed than the linear model it trained on.
- **Safety:** no falls or contacts in any dash under any law. A stop from 5 m/s and a 10 cm uneven dash also completed under every law, the latter with one body contact under the linear law only.
- **Limits:** under all three laws the rear knee passes its joint stop (negative margin) and exceeds its zero-torque speed. Under the final law that is about 1.4 × 12.15 ≈ 17 rad/s. On hardware the organizers derate a joint that reaches its limit, so this is the main deployment risk.
- **Comparability:** with sensor noise added, the linear-law dash (17.42 s at cap 5.8) agrees with the noise-free sweep (17.38 s) to 0.04 s.

**Motor use and wheels** (team notes, linear law):
- Leg torque requests saturate the linear clip 44 / 75 / 78% of the time at 5 / 6 / 6.5 m/s.
- Wheels peak at 39.0 rad/s measured on the flat dash, against 40 usable and 45 no-load. The wheel command targets reach the 40 rad/s soft-limit knee.

**Gait and posture** (team ladder, reported):
- Diagonal trot synchrony 0.93 at ≥ 4 m/s but 0.12 at 2 m/s.
- Trunk pitch SD rose from 0.28 to 0.64° between A8b and A10.

### 5.3 Robustness-oriented checkpoints (B series)

B3c `model_100` reached **82/93 "in spec" with 2 falls** on the branch's own sweep (reported, B3g notes). Of its 11 in-spec failures, 7 were self-collisions of 0.00–0.07 s, mostly wheel against wheel. The 2 falls were stacked bars (10 kg corner COM, 3 × 250 N pushes, random friction, 20 ms latency, noise).

That sweep (`eval_scenario_dhav1w.sh` @ `143ee7e`) drives every dash with **heading hold "line"** and uses payloads of 10–25 kg. The team sweep behind A10's 69/93 used **no heading hold** and 10 kg payloads. **The two pass counts cannot be compared**, and no pp difference is claimed. B3c's flat speed was not recorded in a comparable form. Its children traded speed for turning:
- B3e: flat dash 6.00 → 5.0 m/s;
- B3d: stalled at 3.0 m/s in turns and fell on blocks, mixed and step courses.

**Yaw tracking at speed** (fraction of the commanded yaw rate held, MuJoCo, reported) improved through the B series, though the A10 and B3c lines were not measured on the same grid. At 4.5 m/s × 1.0 rad/s:
- B1 0.22;
- B1c 0.13–0.17;
- B2 0.34–0.47;
- B3 0.19–0.24;
- B3c 0.21–0.23.

### 5.4 Checkpoint selection

| Criterion | Best recorded | Evidence | Caveat |
| --- | --- | --- | --- |
| Flat speed and 100 m time | **A10 `model_200`** | 17.38 / 17.20 s (sweep, linear); 16.92 ± 0.03 s (P-J, final law) | Knee past its stop and above zero-torque speed under every law |
| Robustness | **B3c `model_100`** | 82/93, 2 falls (branch sweep, reported) | Heading hold on, different payload set; raw output not available; flat speed not comparably recorded |
| Deployment readiness | **None qualifies** | A10 breaks the motor-law limits and fails stacked and offset-payload cases; B3c has unverifiable raw results and brief self-contacts, which the organizers count as failures | — |

We give **no single overall recommendation**: the speed and robustness leaders were measured under different protocols, and neither passes all hard constraints.

**What "final" meant.** The team's notes call A10 `model_200` the "final policy" (28 Nov). That was a **branch selection and an anchor for further training**, not the competition submission. The repository's `submission/final.pt` on the submission branch is a different policy, committed on 20 Nov, and A10 was never written into it.

### 5.5 Ablations available, and their limits

No stage was run as a controlled single-variable ablation with seeds. The cleanest contrasts:
- **Caps at the donor's level vs restarting at 0.5 m/s.** A4 versus A3 share the parent and the `stance_sweep` idea, but differ in four other terms. That restarting erases speed is supported by A, A2 and A3 all losing speed, but it is not isolated.
- **Settle 1.0 s vs 2.5 s.** A8 versus A8b share the parent and every reward. A8b changed the settle and the flat start cap (6.1 → 5.8) together, so the 5.91 m/s result is a combined effect.
- **Speed pay plus effort relaxation.** A10 versus A8c differ in four changes together. A separate experiment on a different branch (speed pay alone, no relaxation) lost speed (team notes), which suggests but does not isolate the relaxation's role.
- **CaT.** Present in four rejected stages, each bundled with other strong terms. Its effect cannot be separated.

---

## 6. Contributions and limitations

### 6.1 Contributions, against the closest prior work

| Candidate | Inherited | Changed on this branch | What the evidence establishes |
| --- | --- | --- | --- |
| Mechanics-guided training ladder: measured decomposition (rim + sweep + slip, per-leg thigh and knee power by phase) driving one-change stages | Speed decomposition first measured on `deva-split-arch` (`docs/split_vpies_architecture.md` §7) | Footfall, energy, swing-power and stride diagnostics (`scripts/mechanics_dhav1w.py`, `stride_diag_dhav1w.py`, `7a50b6e`); each stage's docstring states the measured cause and the expected effect | A documented engineering method. The baseline-to-A10 gain (22.1 → 17.38 s / 100 m, linear law) came through stages selected this way. It is not a research claim |
| Curriculum findings: start caps at the donor's level; judge the cap only on steady running; per-column cap floors; demote near the reachable speed | `column_speed_and_terrain_levels` curriculum (`deva-split-arch`) | `start_cap_by_column`, `band_settle_s`, `min_cap_by_column`, `demote_err` (A4, A8b, A9/A10) | Empirical finding for this robot: restarting caps lost speed in three stages; adding the settle coincided with +0.06 m/s held at 6.0 (5.85 → 5.91). Not isolated |
| Sprint-only effort relaxation with speed pay above 5 m/s | AER-style energy shaping in the base | `sprint_speed`, `sprint_relaxed` (A10) | Largest single gain (5.91 → 6.08 held, mixed tools). It cost trunk steadiness and knee over-travel |
| CaT with positive-only bootstrap scaling | CaT (Chane-Sane et al., IROS 2024); the team's earlier CaT on `rith-run` | Negative next values are not cut, so a violation can never raise the return | Implemented and unit-tested; used only in rejected stages; **no measured benefit** |
| Split-head VPIES with lock-to-unlock training | VPIES (Ma et al., 2026) | Inherited from `deva-split-arch`; this branch adds only the 40/42 rad/s wheel-target headroom | Carried A10. No ablation against a single head on this branch |

**Strongest defensible claim.** For a split leg/wheel actor on this robot, *what limited speed was the curriculum's speed judgement and the reward balance at the top, not the network*. Eleven reward and curriculum stages on one fixed network, chosen from mechanics measurements, raised held flat speed from 4.73 to 6.08 m/s under the linear model. We know of no cited work that reports this ladder. We did not run a systematic prior-art search, so we make no broader novelty claim.

### 6.2 Remaining failure modes and scope of validation

- **Motor-law compliance.** Under the organizers' final law A10's rear knee passes its stop by 0.12 rad and reaches about 17 rad/s against a 12.15 rad/s zero-torque speed. All A-series training used the linear law.
- **Robustness.** Stacked obstacles fail 0/9; 10 kg offset payloads drift off course (no heading assist in the hidden evaluation); 20–30 ms latency fails at cap 6.5. Self-contacts of a few milliseconds count as failures.
- **Low-speed gait.** Trot synchrony is 0.12 at 2 m/s.
- **Compute.** The network has about 0.58 M values and a 50-frame history. A same-architecture checkpoint fits the 20 ms tick at 13.7 ms mean; A10 itself was not timed.
- **Validation scope.**
  - No hardware runs.
  - The hidden simulation evaluation is unknown.
  - Most team results are single-seed.
  - The B-series sweep outputs and all training logs are on a cluster we could not access (Section 8).

---

## 7. Conclusion and references

`shravan_split_arch2` turned a 4.73 m/s split-head baseline into A10 `model_200`:
- 100 m from standing in 17.38 s at its native cap, 6.08 m/s held, under the linear motor law;
- 16.92 ± 0.03 s under the organizers' final law with sensor noise.

That is the fastest checkpoint the team recorded with a trotting gait. It gets there by over-travelling its knees under every motor law, and it passes 69 of 93 team-sweep cases. The terrain and turning ladder that followed produced a more robust checkpoint on a different protocol (B3c, 82/93 with heading assist), but did not recover A10's flat speed. Neither checkpoint meets all of the brief's hard constraints at the branch tip.

**References** (verified against arXiv, DOI or proceedings records):
1. Y. Ma, H. Yu, K. Guo, B. Xing, X. Ren, D. Zheng. "VPIES: Variational Privileged Information Encoder as Scaffold for Legged Locomotion Learning." IEEE RA-L 11(4):5119–5126, 2026. doi:10.1109/LRA.2026.3666686
2. S. Zhou, S. Liu, R. Wang. "Learning Robust and Flexible Locomotion of Wheel-Legged Quadruped Robots in Complex Terrains." IROS 2025, pp. 2376–2383. doi:10.1109/IROS60139.2025.11247698
3. X. Yang et al. "Energy-Efficient Omnidirectional Locomotion for Wheeled Quadrupeds via Predictive Energy-Aware Nominal Gait Selection." IROS 2025. arXiv:2601.10723
4. E. Chane-Sane, P.-A. Leziart, T. Flayols, O. Stasse, P. Souères, N. Mansard. "CaT: Constraints as Terminations for Legged Locomotion Reinforcement Learning." IROS 2024. arXiv:2403.18765, doi:10.1109/IROS58592.2024.10802334. *(Implemented in `split_vpies_cat_ppo.py`.)*
5. Y.-H. Shin, T.-G. Song, G. Ji, H.-W. Park. "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion." arXiv:2312.17507, 2023. *(A8's motor-operating-region penalty.)*
6. "Breaking speed scaling in quadrupedal robots via Huygens' coupled-pendulum dynamics." arXiv:2609.13290, 2026. Cited in the code as "Jin et al."; title verified, full author list not verified. *(The negative-power framing of stage A's penalty.)*
7. A. Ramé et al. "Rewarded soups: towards Pareto-optimal alignment by interpolating weights fine-tuned on diverse rewards." NeurIPS 2023. arXiv:2306.04488. *(Motivates the weight-merge tool; no merged policy was evaluated.)*
8. B. Liang et al. "Adaptive Energy Regularization for Autonomous Gait Transition and Energy-Efficient Quadruped Locomotion" (AER). ICRA 2025. arXiv:2403.20001. *(Inherited energy term.)*
9. J. Schulman et al. "Proximal Policy Optimization Algorithms." arXiv:1707.06347, 2017.

## 8. Evidence appendix

See `shravan_split_arch2_experiment_appendix.md`. It holds:
- refs and SHAs;
- the 26-commit ledger;
- the run and checkpoint IDs from each stage's docstring;
- artifact hashes;
- the sweep recomputation;
- the P-J commands and settings;
- the list of missing evidence.
