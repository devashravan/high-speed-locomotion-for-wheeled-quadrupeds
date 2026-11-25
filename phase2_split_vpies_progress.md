# Phase 2 split-VPIES ladder: what we changed, what worked, where we are

Branch `deva-split-arch`. Robot DHAV-1W (22.91 kg), blind policy, split-head VPIES actor
(wheel head + leg head, `xterra_loco/mjlab/rl/split_vpies.py`). Every stage below keeps the
actor, critic, actions, actuators, robot model and deploy contract unchanged, so each one
warm-starts under the strict load. Only rewards, curriculum, CaT constraints and the
starting speed caps change.

Status on 2026-11-24: **A6 `model_900` is the best policy so far.** It holds about
5.72 m/s on flat (A4 `model_300`: 5.34 at the same command) and does 50 m from standing in
9.87 s. It had no falls in any eval or in 48 pushes.

---

## 1. How the numbers were measured

| Source | What it is | Caveat |
|---|---|---|
| TensorBoard `Curriculum/speed_terrain_levels/cap/flat` | Fleet speed cap on the flat column; rises 0.1 m/s when flat rel_err < 0.10 | Measured under full randomisation (payload −1…+11 kg, friction, pushes), so it reads lower than clean speed. It does **not** show top speed. |
| `scripts/eval_policy_dhav1w.py --terrain flat --axes forward` | One 8 s run per command in plain MuJoCo, 2.5 s transient dropped | One run per point; checkpoint-to-checkpoint noise is large (§5). |
| `scripts/eval_scenario_dhav1w.py` | Standing-start track runs: peak, dash, yaw, pushes | One run per case. |
| `scripts/mechanics_dhav1w.py` | Footfall, energy by joint group, hips in stance, push battery | |
| Leg-work probe (scratchpad, not in repo) | Each axle's speed relative to its hip, split into thigh and knee parts, stance vs swing, plus joint power by phase | Its cm-per-step numbers are inflated by bounces; use the m/s and W columns. |

Speed decomposition used throughout: **body speed ≈ wheel rim speed + leg stance sweep + slip.**

---

## 2. The ladder at a glance

| Stage | Commit | Warm start from | Run | Flat cap (TB) | Best clean eval | Verdict |
|---|---|---|---|---|---|---|
| Phase 2 base (wheels unlocked) | `a86b403` → `7c34011` | Phase 1 `model_4500` | `2026-11-18_13-34-29` | 5.1 | **4.96 @ 5.0**; 4.60 steady @ 4.5; 4.73 @ 5.5; 100 m 22.1 s (`model_1500`) | Baseline. Worked. |
| A: stroke | `a8ae2cf` | P2 `model_1500` | `2026-11-21_13-51-47_stroke` + `…_stroke_resume` | stuck at 4.7 for 1000 iters | 3.9–4.2 whatever the command; 100 m 25–27 s (`model_2100`) | ✗ Slower |
| A2: stroke 2 | `e4c8e07` | A `model_2400` | `2026-11-22_17-09-08_stroke2` | peaked 4.2 @ iter 629, fell back to 3.7 | — | ✗ Slower |
| A3: sweep | `e4777d0` | P2 `model_1500` | `2026-11-23_09-43-41_a3_sweep` | 4.8 @ iter 756 | 4.06 @ 4.5 (`model_800`) | ✗ Slower |
| **A4: launch** | `0d20190` | P2 `model_1500` | `2026-11-23_13-09-55_a4_launch` | 5.8 @ iter 316 … 6.0 @ iter 1345 | **5.45 @ 5.5**, 5.34 @ 5.7; 100 m 19.68 s (`model_300`) | ✓ **Breakthrough 1** |
| A5: cadence | `0bedfa6` | A4 `model_300` | `2026-11-24_10-07-29_a5_cadence` | 5.9 @ iter 571 | 5.20 @ 5.0, 4.88 @ 5.7 (`model_300`) | ✗ Slower at the top |
| **A6: legwork** | `f0ce862` | A4 `model_300` | `2026-11-24_12-12-48_a6_legwork` | 6.0 @ iter 118 (stopped at about 978) | **5.67 @ 5.7, 5.72 @ 6.0**; held about 5.72–5.81 (`model_900`) | ✓ **Breakthrough 2** |

### Breakthrough checkpoints

| # | Checkpoint | Iteration | What changed in it |
|---|---|---|---|
| 1 | `phase2/2026-11-23_13-09-55_a4_launch/model_300.pt` (`model_300_jit.pt` for eval) | **300** (flat cap 5.7 @ 239, 5.8 @ 316) | First policy past 5 m/s: 5.45 at a 5.5 command, 100 m 19.68 s (P2 base: 22.1 s). |
| 2 | `phase2/2026-11-24_12-12-48_a6_legwork/model_900.pt` (`model_900_jit.pt`) | **900** (A6 `model_300` and `model_600` were not faster than A4; the jump falls between iterations 600 and 900) | Thigh-driven stance stroke; held speed about 5.72 m/s; straight runs. |

---

## 3. Stage by stage

### Phase 2 base: wheels unlocked (`phase2_env_cfg_split_vpies.py`, `split_vpies_unlocked_rl_cfg.py`)
- **Split:** wheels take min(vx, 32 rad/s × R = 2.75 m/s) through the feed-forward plus the wheel head; the legs get the rest. Wheel targets are soft-limited at 38/40 rad/s.
- 8 s episodes, flat target 6.5 m/s, friction U(0.3, 1.5), gait terms gated on the legs' share of the command, stall rule, `heading_hold` −2, speed caps judged on relative error only.
- **Earlier run `2026-11-17_22-12-58`** (split 34, no wheel limit, friction floor 0.04) plateaued. Wheels were asked for 40–43 rad/s and saturated, and the flat cap fell 5.3 → 4.1 on low-friction envs. This led to split 30 → 32, the soft limit, and friction 0.3–1.5.
- **`model_1500`:** body 4.95 = rim 2.57 + sweep 2.09 + slip 0.29 m/s.
  - Duty 0.19–0.23; no wheel on the ground 42 % of the time.
  - Rear calves at 9.1–9.9 rad/s against a 9.52 no-load; thighs 6–8 of 19 rad/s.

### A: stroke (rejected)
- **Goal:** turn the pendulum swing into a longer, thigh-driven stroke with more ground contact.
- **Changes:**
  - flight pay capped (air 0.10 s, clearance 4 cm on flat);
  - `stance_duty_floor` −2;
  - CaT on calf speed > 0.9 × no-load and on the same-side wheel gap;
  - `stance_thigh_power` +0.002;
  - `touchdown_rim_match` −3, `wheel_braking_slip`, `leg_negative_power` −0.001;
  - termination −200 → −500.
- **Result:** 3.9–4.2 m/s whatever the command; flat cap stuck at 4.7.
  - **Kept:** wheel share 2.57 → 2.84 m/s; slip went from braking (+0.29) to thrust (−0.13).
  - **Lost:** leg stroke 2.09 → 1.32 m/s, because the knee folded against the thigh in stance.
  - **Exploit:** wheel chatter to fake contact for the duty floor.

### A2: stroke 2 (rejected)
- Duty floor counts contact only after 30 ms (floor max 0.30), new `stance_stroke` +1.0, `wheel_bounce` −5.
- The cap peaked at 4.2 (iteration 629), then slid to 3.7.

### A3: sweep (rejected)
- Back to Phase 2's fast trot: calf CaT off, duty floor off, flight pay restored. Kept the wheel-side fixes; new `stance_sweep` +1.0.
- `model_800`: 4.06 m/s at 4.5, stroke 1.27 m/s, 3.25 strides/s.
- **Lessons:**
  - Every warm start that restarted the speed caps at 0.5 m/s spent hundreds of iterations below 3.5 m/s, where the wheels carry the robot, and lost leg speed.
  - The braking check in `stance_sweep` counted rolling friction and rejected 32–58 % of stances.

### A4: launch ✓ (breakthrough 1)
- **Changes against Phase 2:**
  - **Curriculum starts at the donor's level:** flat 4.5, uneven 3.9, blocks 2.0, hurdles 2.5 m/s. Payload and pushes at full range from iteration 0.
  - `stance_sweep` +2.0, with the braking check net of rolling friction.
  - `swing_clearance` capped at 5 cm on flat.
  - `launch_speed_deficit` −0.5 (speed short of the command in the first 2 s after a speed-up).
- **TensorBoard:** flat cap 4.5 → 5.0 by iteration 85, 5.5 by 170, 5.7 by 239, 5.8 by 316, 5.9 by 468, 6.0 by 1345. Flat rel_err settles at 0.13–0.14.
- **`model_300` eval:**

  | Command | 4.0 | 4.5 | 5.0 | 5.5 | 5.7 | 6.0 |
  |---|---|---|---|---|---|---|
  | vx | 4.14 | 4.61 | 4.98 | **5.45** | 5.34 | 5.20 |

  - CoT 0.64 at 4.0 and 0.68 at 4.5. Yaw wobble 0.25 rad/s at 5.7. 100 m in 19.68 s.
  - **Swing antagonism** (probe at 5.7): the knee pushes +49 W while the thigh brakes −46 W (front) / −29 W (rear) in the same swing.
  - In stance the thigh does most of the sweep. Rear knee at 99–100 % of no-load; rear lift-off −12.5 cm vs front −9 cm.

### A5: cadence (rejected)
- **Changes on A4:**
  - flat start 5.7;
  - lighter swing near top speed (clearance 4 cm, air cap 0.16 s);
  - wider `stance_sweep` window, weight 1.5;
  - `rear_knee_stop` −2.0;
  - wheel-gap CaT.
- **`model_300`:**

  | Command | 4.0 | 4.5 | 5.0 | 5.5 | 5.7 | 6.0 |
  |---|---|---|---|---|---|---|
  | vx | 4.27 | 4.64 | 5.20 | 4.96 | 4.88 | 4.75 |

  - Front thigh swing range fell 0.51 → 0.42 rad; leg share of speed 2.46 → 2.07 m/s.
  - TB at iteration 640: cap 5.9, rel_err 0.15, wheel std at its 0.5 cap.
- **Lesson:** capping the swing (4 cm, 0.16 s) and a hard knee stop (−2.0) cut the stroke the speed comes from.

### A6: legwork ✓ (breakthrough 2) (`phase2_env_cfg_split_vpies_legwork.py`)
- **Changes on A4** (not A5):
  1. Curriculum starts at flat 5.5, uneven 5.0, blocks 2.0, hurdles 2.5 m/s.
  2. `swing_negative_work` −0.002 per W: braking power (−τω > 0) of the thigh and calf on every leg whose wheel is off the ground. Stance is free.
  3. `rear_knee_stop` −0.5 (soft guard, margin 0.03 rad), not A5's −2.0.
- **TensorBoard:**
  - flat cap 5.5 → 6.0 by iteration 118, then flat for about 850 iterations (rel_err 0.13–0.15, ceiling 6.5);
  - `swing_negative_work` −0.088 → −0.078 (only 11 % lower);
  - wheel std at its 0.5 cap from about iteration 400;
  - falls on flat 1–2 %;
  - training stopped at about iteration 978.

---

## 4. Current result: A6 `model_900`

### 4.1 Speed by checkpoint (eval_policy, flat, clean)
| Command | A4 300 | A6 300 | A6 600 | **A6 900** |
|---|---|---|---|---|
| 4.5 | 4.61 | 4.49 | 4.73 | 4.82 |
| 5.0 | 4.98 | 4.83 | 5.20 | 5.19 |
| 5.5 | 5.45 | 5.22 | 5.33 | **5.52** |
| 5.7 | 5.34 | 5.38 | 5.29 | **5.67** |
| 6.0 | 5.20 | 5.34 | 5.24 | **5.72** |
| CoT @ 4.5 cmd | 0.677 | 0.663 | 0.659 | 0.689 (at 4.82 m/s) |

### 4.2 Peak speed: it holds about 5.75 m/s whatever the command (eval_scenario, standing start)
| Command | Mean | Held | Time to 90 % of command | Steady CoT |
|---|---|---|---|---|
| **5.7** | 5.64 | 5.72 | **2.24 s** | 0.704 |
| 6.0 | 5.70 | 5.76 | 2.64 s | 0.681 |
| 6.3 | 5.65 | 5.71 | 3.50 s | 0.678 |
| 6.6 | 5.65 | 5.81 | never reached | 0.680 |
| 7.0 | 5.59 | 5.71 | never reached | 0.679 |

**5.7 is the best dash command.** Higher commands only make the launch slower.

### 4.3 Dash
- **50 m from standing: 9.87 s** (5.06 m/s average, 5.72 held).
  - 6.8 m to reach 90 % of the command.
  - Heading drift 1.5°, lateral 0.11 m, no self-collision or body contact, 65° of margin before a fall.
- 100 m was not measured. At the held speed it would be about 18.6 s (arithmetic only); A4 `model_300` measured 19.68 s.

### 4.4 Probe at a 5.7 command (per leg): A4 `model_300` vs A6 `model_900`
| | A4 300 | A6 900 |
|---|---|---|
| vx | 5.37 | 5.71 |
| Wheel rim speed | about 2.9 m/s | about 2.9 m/s (unchanged) |
| Stance axle speed from the **thigh**, front / rear | −2.02 / −1.47 m/s | **−2.76 / −2.17** |
| Stance axle speed from the **knee**, front / rear | −0.26 / −0.65 | +0.11 / −0.34 |
| Thigh stance +P, front / rear | 9.8 / 5.1 W | **15.2 / 17.2 W** |
| Duty, front / rear | 0.21 / 0.18 | 0.19 / 0.19 |
| Front touchdown / lift-off vs hip | −3.1 / −8.8 cm | **+6.0 / −4.3 cm** |
| Rear touchdown / lift-off vs hip | −4.7 / −12.6 cm | −9.9 / −12.3 cm |
| Swing thigh −P, front / rear | −46 / −29 W | −52 / −36 W (worse) |
| Swing knee +P, front / rear | +49 / +46 W | +58 / +50 W (worse) |
| Heading drift / lateral drift (9 s) | 2.1° / 1.50 m | 0.6° / 0.02 m |
| Leg / wheel torque saturation | 71 % / 22 % | 59 % / 26 % |

**Mechanics** (`mechanics_dhav1w.py` at 5.7, vx 5.71):
- 3.9 strides/s; diagonal (trot) correlation 0.68; chatter share 0.012.
- No wheel down 52 % of the time, about the same as A4.
- Thigh work in J/m: front +11.0 / −19.2 (A4 +7 / −18), rear +7.7 / −13.3 (A4 +3 / −11).

### 4.5 Wheels: at the network's own speed ceiling
- At 4.5–6.0 m/s: ω 33–34 rad/s and rim 2.8–2.95 m/s at every command.
- Wheel targets average 37–38 rad/s, with peaks at 39.98, right at the soft limit of 40 (`split_vpies_unlocked_rl_cfg.py`).
- Wheel torque is about 2 N·m and nearly all of it goes to losses (about 1.85 N·m: damping, rolling, friction). Net ground torque is about 0.
- So everything above about 2.9 m/s comes from the legs' stroke.

### 4.6 Robustness
- **Push battery** (250 N for 0.1 s, 4 directions × 4 gait phases, at 2.5 / 4.5 / 5.0 / 5.5 m/s): **0 falls in 64.**
  - Back pushes cost 1.0–1.2 m/s, recovering in 0.27 s at 2.5 m/s and 0.6–0.76 s at 4.5–5.5.
  - Side pushes: roll up to 9.9°, speed loss ≤ 0.22 m/s.
  - The 0.10 s recovery shown for front and side pushes is the metric's floor, not a measurement.
- Falls in every forward eval: 0.

### 4.7 Open problems
1. **Turning at speed:**

   | vx | wz command | wz held |
   |---|---|---|
   | 0.5 | ±1.0 | ±0.95 ✓ |
   | 2.5 | ±1.0 | ±0.68 |
   | 4.5 | ±1.0 | ±0.04 ✗ |
   | 5.5 | ±1.0 | ±0.01 ✗ |

   Training limits |vx·wz| to 3 m/s² (`max_turn_accel`), so the 4.5 and 5.5 tests were out of range. An in-range test (0.6 at 4.5, 0.5 at 5.5) is still to run.
2. **Overspeed at mid commands:** 4.5 → 4.82 and 5.0 → 5.19 (A6 `model_300` tracked 4.5 → 4.49).
3. **Swing antagonism grew** (§4.4): the −0.002 penalty was too weak; the speed came from the stance stroke instead.
4. **Checkpoint noise:** 600 was slower than 300 and 900 jumped. Checkpoints 700 and 800, and runs with sensor noise, are not checked yet.
5. `deploy.yaml` forward limit is 5.5 (the training start cap); the policy is used at 5.7. Fix before submitting.

---

## 5. What we learned

- **Don't restart the speed caps at 0.5 m/s on a warm start.** A, A2 and A3 all lost the donor's leg speed while the fleet re-climbed through wheel-only speeds. Starting at the donor's level (A4, A6) is what worked.
- **Don't cap the swing.** The duty floor, flight caps (0.10 s / 4 cm, then 0.16 s / 4 cm), calf-speed CaT and the −2.0 knee stop (A, A2, A5) all shortened the stroke, and the stroke is where speed comes from.
- **The wheels are at their limit by design** (rim about 2.9 m/s, soft limit 40 rad/s). Raising wheel caps saturated the wheels in Phase 2's first run. Remaining speed has to come from the legs.
- **Thigh-driven stance stroke is the lever that paid** (A6): thigh stance speed +37 % front and +48 % rear, front leg reaching ahead of the hip, rear duty equal to front.
- **TensorBoard's flat cap does not show top speed.** A4 and A6 both sat at a 6.0 cap with rel_err about 0.13–0.14, while clean top speed rose from 5.45 to about 5.75. Judge a stage by the eval sweep per checkpoint.
- **Eval split-arch checkpoints with the `_jit.pt` file.** The raw `.pt` has conv encoders, which the eval scripts can't rebuild.

## 6. Artifacts
- A6 evals: `Downloads/a6_analysis/` (topspeed 300/600/900, mechanics, push, probe) and `Downloads/a6_900_eval_2026-11-24/analysis/a6_900_eval/` (peak, dash, yaw, pushes at 2.5/4.5/5.5, `SUMMARY.txt`).
- A4 donor: `Downloads/a4_launch/model_300.pt`, `model_300_jit.pt`.
- Server runs: `~/soumil/deva-split-arch/logs/him_rsl_rl/mjlab/dhav1w/split_vpies_<stage>/phase2/<run>/`.
