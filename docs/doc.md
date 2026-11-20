# High-speed run session log (6 Nov 2026)

Owner: Rith. A summary of everything done in this session: code changes, cluster work, evaluations and findings.

---

## 1. Goal

The aim is to beat the leaderboard top speed.

| Who | Top speed | What it is |
|---|---|---|
| Us | 3.7 m/s | Soumil `model_7299` |
| 1st place | 5.15 m/s | |
| xTerra baseline | 5.54 m/s | |

The wheels cap out at about 3.3–3.9 m/s: above 45 rad/s a grounded wheel can only brake. So going past ~4 m/s needs a leg-running gait. The plan is to train from scratch on Soumil's Stage 5 code with techniques from the Hound paper added (Shin et al., *RL for High-Speed Quadrupedal Locomotion With Motor Operating Region Constraints*, 6.5 m/s).

---

## 2. Branch `rith-run`

- **Base:** `origin/soumil` @ `eba1e80` ("Add new_env_cfg.py").
  - Soumil restructured his branch on 5 Nov. `phase3_env_cfg.py` is gone (the old code is only on `soumil_old`).
  - `new_env_cfg.py` now holds stages 1–4, and Stage 5 had not been ported to it.
- **Commits:**
  - `a0e0ca7`: Add highspeed_run tasks (Stage 5 + Hound recipe, trot/bound)
  - `a7173d5`: highspeed_run: per-episode dash from a 2.5 m/s cap, wheel std cap 0.5
- **`rith` vs `rith-run`:**
  - `rith` is the original branch (eval script, docs, cleanup) on `main`.
  - `rith-run` is the run branch on Soumil's restructure.
  - They have different bases, so both are kept for now.

### Files (placed per CLAUDE.md; the existing mdp code only gained additions)

| File | What |
|---|---|
| `config/dhav1w/highspeed_run_env_cfg.py` (new) | `new_env_cfg` + estimator label + Stage 5 (ported) + Hound changes |
| `config/dhav1w/highspeed_run_rl_cfg.py` (new) | velocity-estimator runner cfg + exploration settings + mirror switch, 6000 iterations |
| `config/dhav1w/__init__.py` | registers the 2 tasks (runner `Dhav1wVelocityEstimatorRunner`) |
| `mdp/commands.py` | + `XTerraRunVelocityCommand(Cfg)`: dash episodes, continue clamp, start ramp |
| `mdp/domain_randomization.py` | + `record_continue_state` (step), `continue_from_recorded_state` (reset) |
| `mdp/rewards.py` | + `speed_gated`, `trot_gait`, `wheel_swing_height` |

The actor observations, actions, network, `clip_actions`, the 50 Hz rate and the deploy format are unchanged.

### Tasks

| Task | Experiment | Mirror |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedRunTrot-Dhav1w-Phase3` | `mjlab/dhav1w_highspeed_run_trot` | off |
| `xTerra-Mjlab-Velocity-HighSpeedRunBound-Dhav1w-Phase3` | `mjlab/dhav1w_highspeed_run_bound` | on |

Logs: `logs/him_rsl_rl/mjlab/dhav1w/highspeed_run_{trot,bound}/phase3/<TS>/`

### Changes vs Stage 5

g is the speed gate: 0 at a commanded 3.2 m/s, 1 at 4.2 m/s.

- **A2: restart at speed.** 25% of timed-out episodes restart from their final state, moved to the new spawn. The first command is within ±2 m/s of the robot's speed.
- **A3: start ramp.** At-rest starts ramp the xy command from 0 over 1 s.
- **A4: higher ceiling and dash episodes.**
  - The speed cap goes up to 7 m/s; the tracking std caps and the progress cap scale with it.
  - Dash episodes: once the cap reaches 2.5 m/s, 35% of flat-column episodes command 4.5–7 m/s straight ahead.
  - Dash episodes never count in the speed curriculum's test.
- **A5: tracking boost.** Forward tracking terms are scaled by (1 + g).
- **A6: gait guidance at speed.**
  - Trot variant: `trot_gait` +1.0·g, replacing `bound_gait`.
  - Bound variant: `bound_gait` raised from 0.5 to 1.0.
- **B1: landing speed.** `foot_descent_penalty` × g, weight −2.
- **B2: swing clearance.** `wheel_swing_height`, an 8 cm target × g, weight −1.
- **C1: exploration.** Entropy 0.005. The std cap is 0.5 (1.0 in the first run).
- **C2: more flat ground.** Terrain proportions: flat 0.40, rough 0.15, slopes 0.10 + 0.10, obstacles 0.15, stairs 0.10.
- **Mirror off for trot.** A mirror-symmetric policy can't break symmetry from a symmetric start, so it could never start a trot.

### Verification (cloud, CPU, real mjlab 1.5.3)

- The final config is identical to the version built on old Phase3 Stage 5. `new_env_cfg()` equals old Stage 4, apart from the estimator label.
- Mechanism tests passed:
  - dash episodes;
  - the ramp (linear, 0 at `reset()`);
  - continue-at-speed (state restored, command clamp);
  - the new terms are 0 below 3.2 m/s;
  - the tracking boost is ×1 at 1 m/s and ×2 at 5 m/s.
- A 2-iteration `train.py` run produced checkpoints, the `_jit.pt` export (360 → 16), `deploy.yaml` and `agent.yaml`.
- Dash test: dash episodes never enter the speed-test window, while the other flat-column episodes do.

---

## 3. Training runs

### Run 1 (trot, `a0e0ca7`): failed, stopped at iteration ~1100

The speed cap was stuck at 0.5 m/s. Tracking was fine (13% relative error), but at-cap falls were 13–27%, against an 8% limit.

My mistakes:
1. Dash falls were counted in the speed test, because dashes were per-segment and the fall check works per episode.
2. Dashes were on from step 0.
3. The std cap of 1.0 doubled the wheel noise.

Other contributors:
- Training from scratch with every disturbance on from step 0.
- The tests checked each part separately, not the curriculum interaction.

### Run 2 (trot, `a7173d5`): working

Started 6 Nov 04:34 on cluster GPU 0, shared with someone else's job.

- Cap 0.5 until iteration ~500, then 0.5 → 2.0 m/s by iteration ~860, close to the maximum rate (+0.1 every 20 iterations).
- A short pause at 2.0 m/s is normal. It only counts as a plateau after 400+ iterations with no change.
- Next milestones:
  - 2.5 m/s: dash episodes start.
  - 3.2 m/s and above: the stride penalties relax and `trot_gait` should begin to rise.
- If it stalls, check `atcap_rel_err` (< 0.20), `atcap_abs_err` (< 0.35) and `atcap_fall_frac` (< 0.08). If falls are the blocker, the next fix is to delay pushes, the yaw moment and the payload until the cap reaches 1.5 m/s.

The bound run hasn't started yet; it waits for a free GPU.

---

## 4. Cluster notes (`vineet51005@192.168.104.73`, vitallab2)

- The account is shared. The CpgE5 and Vpies jobs belong to teammates: don't kill them.
- GPUs:
  - 0 and 3 were free at first.
  - Later all 4 were busy, and the trot run shares GPU 0.
  - Use `CUDA_VISIBLE_DEVICES=N` with `--device cuda:0`.
- tmux: `tmux new -s trot`, detach with Ctrl+B then D, `tmux attach -t trot`, `tmux ls`.
- TensorBoard:
  - On the cluster: `tensorboard --logdir logs/him_rsl_rl/mjlab/dhav1w/highspeed_run_trot/phase3 --port 6007` (in tmux `tb`).
  - On the PC: `ssh -L 6007:localhost:6007 vineet51005@192.168.104.73`, then open http://localhost:6007.
- Train:
  ```bash
  CUDA_VISIBLE_DEVICES=0 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedRunTrot-Dhav1w-Phase3 \
      --experiment_name mjlab/dhav1w_highspeed_run_trot --logger tensorboard --device cuda:0 2>&1 | tee trot_train.log
  ```
- Check:
  ```bash
  grep -a "Learning iteration" trot_train.log | tail -1
  grep -a "speed_cap_x\|atcap_rel_err\|atcap_fall_frac" trot_train.log | tail -3
  ```

---

## 5. Evaluations (PC, WSL)

### Leaderboard eval script

`scripts/leaderboard_eval_dhav1w.py` is not in git. It is in `logs/leaderboard_eval.tar.gz`; restore it with `tar -xzf logs/leaderboard_eval.tar.gz scripts/leaderboard_eval_dhav1w.py`.

- It works on `rith-run` with the new `sim2sim`.
- Use `--workers 1`. With 4 workers, the shared `scene_flat.xml` gets rewritten mid-read ("ParseXML: empty file").
- Always pass `--vmax`: `deploy.yaml` stores the *starting* speed limit (Manit's says 0.5 m/s).
- Stability counts: the full suite has 23 gated scenarios, `--quick` has 13, and `--only dash100` has 2 (its sim score is meaningless).

### Results, Manit's checkpoints (`logs/teammates/manit/p5_eval/p5_eval/`)

| Checkpoint | Top speed | 100 m | Stability | Sim score |
|---|---|---|---|---|
| **`p5_student`** (model 2499) | **4.08 m/s** | **25.3 s** | 13/13 (quick) | 87.2 |
| `p5_student_ft` (model 3999) | 3.92 m/s | 26.4 s | 13/13 (quick) | 88.1 |
| `p5_student_ft`, commanded 6 m/s | 3.72 m/s | 27.7 s | 2/2 | n/a |
| `p4_student_ft` (model 3999) | 3.32 m/s | 30.9 s | 13/13 (quick) | 82.9 |
| Soumil `model_7299` (submitted, 3.7 on the leaderboard) | 3.80 m/s | — | 23/23 (full) | — |

- `p5_student` is the team's fastest so far. Our proxy reads ~3% high, so expect about 4.0 m/s on xTerra's leaderboard.
- Before submitting it, run the full suite (no `--quick`) and check with Manit.
- Commanding above the training range makes it slower: its real ceiling is about 4.1 m/s (wheel-rolling).

### Umang's course eval

`scripts/eval_course_dhav1w.{sh,py}` and `_course_builder.py`, placed in `scripts/`. All their imports exist on `rith-run`.

```bash
SPEEDS="4.0 5.0" bash scripts/eval_course_dhav1w.sh <policy_jit.pt> [--corridor-speed 1.0] [--sections ...]
VIEWER=1 ... / VIDEO=1 ... / HARD=1 ...
```

`p5_student` at 4 and 5 m/s fell in the corridor at ~44.5 of 53.8 m. The test's operator enters the 90° turn at 4 m/s, a yaw cap of 1 rad/s gives a ~4 m turning radius, it hits the wall and rolls 50°. Rerun with `--corridor-speed 1.0`.

| Section | Speed | Notes |
|---|---|---|
| uneven | 3.4–3.6 m/s | strong |
| push (150 N) | ~3.6 m/s | deviates 0.33–0.50 m, recovers in ~0.2 s: solid |
| drop | ~2.6 m/s | fine |
| blocks | ~1.9 m/s | roll/pitch spikes to 49–56°, 0.74 m drift: near-falls |
| hurdles | ~2.4 m/s | roll spikes of 35–50° |
| stairs | ~1.0 m/s | slow, highest wheel slip |

Cost of transport is about 1.0. On flat ground the top speed is ~4.2 m/s, consistent with a wheel-rolling policy.

### Viewer for a straight dash

```bash
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  --policy <policy_jit.pt> --cmd-vel 4.0 0.0 0.0 --duration 30 --viewer    # or --video-out x.mp4
```

---

## 6. Housekeeping done

- My temporary files on the PC (bundle, patches) were removed.
- `rith-run` has no upstream pointing at `soumil`, so a bare push can't go to Soumil's branch.
- The first branch switch on the PC half-failed (deletes weren't permitted yet). It was restored cleanly after delete permission was granted, and nothing was lost.
- `tests/test_vpies.py` is Umang's (PR #5) and is on every branch. Leave it.
- `logs/` is git-ignored: teammates' checkpoints and the eval tarball live there.
- Project doc: `claude/highspeed-run-experiment.md`.

## 7. Next steps

1. Watch run 2's cap climb past 2.5 (dashes start) and 3.2 (`trot_gait` should rise).
2. Start the bound run when a GPU frees up.
3. Run the full-suite eval of Manit `p5_student` and discuss submitting it with the team.
4. If the cap stalls on falls, delay the disturbances until the cap reaches 1.5 m/s.

---

## 8. Run 2 result (trot, `a7173d5`): ❌ rolls, no running gait

Run `2026-11-06_04-34-59` on cluster GPU 0, still running at iteration ~2850 of 6000.

### Curriculum timeline

| Iteration | Cap (m/s) | Notes |
|---|---|---|
| 0–500 | 0.5 | warm-up |
| 500–860 | 0.5 → 2.0 | near the maximum rate |
| ~860 | 2.0 | short pause on falls (`atcap_fall_frac` 0.11 > 0.08), cleared on its own |
| ~1100 | 2.5 | dashes start |
| ~1340–1440 | 3.1 | 100-iteration pause at the wheel ceiling |
| ~1500–1950 | 3.5 → 3.8 | |
| **1950–2850+** | **3.8, flat for 900 iterations** | `atcap_abs_err` 0.40–0.43 > 0.35 blocks raises; falls fine (0.07) |

At the cap: `atcap_abs_err` ≈ 0.43 at a 3.8 command, so the real speed is ~3.4 m/s.
`trot_gait` peaked at 0.12, then fell back to ~0.06. The gait never formed.

### Evaluation

Checkpoints 2000–2800 were copied to the PC (`logs/cluster_trot/run2/`, with `params/`) and viewed with
`VIEWER=1 SPEEDS="4.0" bash scripts/eval_course_dhav1w.sh logs/cluster_trot/run2/model_N_jit.pt --sections start --start-len 100`.

**Result: every checkpoint rolls on all four wheels.** No trot, no flight, no leg push.
This is a wheel-skating policy at the ~3.3–3.4 m/s ceiling, slower than Manit `p5_student` (4.08 m/s).

### Why it rolls (diagnosis)

1. **Rolling is a strong local optimum, and running is far from it.**
   - Up to ~3.4 m/s the wheels give full tracking for little cost.
   - Running needs a discontinuous change (Soumil's Stage 5 notes, `soumil_old:CHANGES.md`):
     - the stance wheel must be *held*, counter-rotating at ≈ −11 rad/s, so the leg can push through it (a free wheel passes only τ/R);
     - a swing pair must leave the ground.
   - Small exploration around rolling never finds that, so no gradient points to it.
2. **The gait reward is sparse at the rolling optimum.**
   - `trot_gait` pays 0 while all four wheels are down (the overlap factor), so a rolling policy gets no signal from it.
   - The only signal comes from accidental lifts in dashes, and it was too weak to compete: peak 0.12.
3. **Nothing rewards speed *above* the rolling limit as such.**
   - Tracking is a smooth kernel, so 3.4 at a 3.8 command still earns most of it.
   - Manit's Phase 5 adds `beyond_roll_speed` (+1.0): `clamp((v_x − 3.2)/(cmd − 3.2), 0, 1)`, faded in over 3.2–3.6 m/s of command. It pays directly for the part of the command the wheels can't deliver. We have no such term.
4. **The curriculum blocked above the wheel ceiling.**
   - Our speed exam keeps `max_abs_err_up` 0.35 at every cap. Once the wheels saturate, the error grows with the cap, so the cap froze at 3.8.
   - At that cap the gate is g = 0.6, so the gait terms and the penalty relaxations are only partly on for ordinary episodes. Only the dashes (35% of flat episodes) ran at g = 1.
   - Manit's Phase 5 judges the exam on **relative error only above a 3.4 m/s cap** (`speed_from_tracking_rel_above`), so the cap keeps climbing.
5. **Stride penalties are only partly relaxed.**
   - At speed, `flat_orientation`, `base_height`, `action_rate` and `smoothness` keep 50%; `lin_vel_z` keeps 10%, `ang_vel_xy` 20%.
   - `self_collision`, `leg_terrain_contact`, `heading_hold`, `wheel_slip` and `joint_torque_rate` are untouched.
   - All of these charge a flight phase, and none charges rolling.
6. **The actor can't keep time.**
   - The stateless actor sees ~0.12 s of history; a 0.8–1.2 Hz gait has a 0.8–1.25 s period (Manit `reports/Clockfree gaits contact and energy.md`).
   - A trot must emerge as a limit cycle through the body state, which is harder to discover from scratch than a bound with the mirror actor.
   - Every clock-free running result in the literature used a longer history (AER 30 frames, FLORES 13) or a recurrent student.
7. **Training from scratch.** The policy learned to roll for 1900 iterations before any running pressure appeared at g > 0, which entrenched rolling.

### What to change next (not yet run)

| Change | From | Why |
|---|---|---|
| Add `beyond_roll_speed` (+1.0, Manit Phase 5) | — | rewards the speed the wheels can't give |
| Speed exam relative-only above a 3.4 cap (Manit's `speed_from_tracking_rel_above`) | abs-err gate 0.35 | stops the freeze at 3.8 |
| Fade `wheel_air_dwell`, `wheel_contact_cycles`, `flat_orientation`, `base_height`, `action_rate`, `smoothness` fully to 0 above 3.4 | partly relaxed | stops charging flight |
| `_GAIT_WEIGHT` 1.0 → 2.0, `_SPEED_V0` 3.2 → 2.8 | | more gait signal, earlier |
| Run the **bound** variant (mirror ON) | not started | the mirror actor makes the bound the natural symmetric gait (Soumil Stage 5) |
| Warm-start from a fast checkpoint (Manit `p5_student`, or this run's 2800) instead of from scratch | from scratch | skips 2000 iterations of entrenching rolling |
| Plan B (Soumil): a clock-conditioned teacher with a nominal bound, distilled into the stateless student | | if rewards alone never produce running |

Until a running gait exists, **Manit `p5_student` (4.08 m/s, sim score 87.2) stays the best submission candidate.**

---

## 9. Next design: `highspeed_stride` (stroke gait inside the motor operating region)

Implemented 6 Nov on `rith-run`, **not committed, not trained yet**. Verified on CPU (mjlab 1.5.3): config build, mechanism tests, 2-iteration runs of both tasks, warm start from a `highspeed_run` trot checkpoint.

### The physics that picks the gait (Hound's motor operating region)

Every motor follows `tau_max(w) = sat (1 − |w| / w_nl)` (mjlab `dc_motor_clip`):

| Motor | sat | w_nl | Note |
|---|---|---|---|
| hip / thigh | 40 N·m | 19.0 rad/s | |
| calf | 80 N·m | 9.5 rad/s | half as fast |
| wheel | 14 N·m | 45 rad/s | above 45 rad/s (3.87 m/s) a grounded wheel can only brake |

The axle moves 0.354 m per radian of thigh (MuJoCo Jacobian).

- **Pure running at 5 m/s** sweeps the stance foot back at 5 m/s: thigh ≈ 14 rad/s, where the motor has only ~25% of its torque left (calf worse). On this robot that is close to infeasible.
- **Stroke gait:** keep the wheels rolling just under their limit (~40 rad/s = 3.4 m/s) and let the stance legs sweep their wheels backwards under the body. For a non-slipping wheel `v_body = ωR + s`, so **5 m/s needs a stroke of only ~1.6 m/s** (thigh ~4.5 rad/s, ~76% of its torque). The swing pair returns through the air. Like a speed skater on wheels: the legs add speed on top of the wheels instead of replacing them.

### Changes on top of `highspeed_run` (trot)

| | Change | Why |
|---|---|---|
| S1 | `stance_stroke` +1.0·g: signed stroke speed of grounded wheels (trunk minus axle forward speed), clipped at 2 m/s | back on the ground pays, forward on the ground costs: only "push on the ground, return through the air" pays. A dense signal that exists right at the rolling optimum |
| S2 | `beyond_roll_speed` +1.5 (Manit Phase 5) | pays the share of the command above 3.2 m/s actually reached |
| S3 | `stance_leg_power` +0.5·g: net mechanical power of grounded legs / 200 W, only while slower than commanded | "use the torque": pays pushing hard when it is still needed |
| H1 | **Hound MOR:** `motor_operating_region` −0.5 (always): PD torque demands outside each leg motor's torque-speed region | the motor clips them silently; with it, `joint_torques` fades out (×(1−g)) and `joint_torque_rate` ×(1−0.9g): torque and power up to the MOR edge are free |
| R1 | `action_rate`, `smoothness` ×(1−0.8g) (was 0.5); `ground_reaction_force_moving` ×(1−0.8g); `soft_landing` ×(1−0.5g) | a 3 Hz stride needs fast legs and hard stance forces |
| R2 | `swing_height` target 8 → 5 cm | a stroke return needs clearance, not a step |
| C1 | speed exam relative-only above a 3.4 m/s cap (Manit); optional starting cap | the 0.35 m/s absolute bar froze run 2 at 3.8. The cap now settles ~20–25% above the real speed |
| C2 | dash lane 4.5–7.0 → 4.0–6.5 m/s | the reachable frontier |
| RL | entropy 0.005 → 0.008 | lets a warm-started (rolling) policy's leg std grow back |

Unchanged: observations, actions, network, std cap 0.5, mirror off, 50 Hz, deploy contract. `highspeed_run` checkpoints warm-start as is.

Note: the Hound paper could not be opened in this session (no web access). H1 follows its central idea, the motor torque-speed region as a constraint instead of a box torque limit; the earlier `highspeed_run` already had its restart-at-speed, swing-clearance and landing terms.

### Files

| File | What |
|---|---|
| `config/dhav1w/highspeed_stride_env_cfg.py` (new) | builds on `dhav1w_highspeed_run_trot_env_cfg` |
| `config/dhav1w/highspeed_stride_rl_cfg.py` (new) | builds on the trot runner cfg; entropy 0.008 |
| `config/dhav1w/__init__.py` | registers the 2 tasks |
| `mdp/rewards.py` | + `motor_operating_region`, `stance_stroke`, `stance_leg_power`, `beyond_roll_speed` |
| `mdp/curriculums.py` | + `speed_from_tracking_stride` |

### Tasks

| Task | Experiment | Start cap | Use |
|---|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedStrideWarm-Dhav1w-Phase3` | `mjlab/dhav1w_highspeed_stride_warm` | 3.0 m/s, 4000 its | `--warm_start` from run 2 `model_2800.pt` (recommended first) |
| `xTerra-Mjlab-Velocity-HighSpeedStride-Dhav1w-Phase3` | `mjlab/dhav1w_highspeed_stride` | 0.5 m/s, 6000 its | from scratch, second GPU |

### Verification (CPU)

- Clipping our `tau_des` with `dc_motor_clip` reproduces the applied actuator torque (≤ 0.06 N·m); MOR penalty 0 at rest, > 0 for a 60 N·m thigh demand.
- Stroke: thighs sweeping back at 4 rad/s on the ground → +1.0; forward → −1.0; front pair only → ~0.6; 0 at a 3.0 m/s command.
- `beyond_roll_speed` 0.43 at v = 4.0, cmd = 5.0 (expected 0.44); power positive for a stance sweep.
- Joint, site and contact orders all FL, FR, RL, RR. Starting cap 3.0 (warm task) / 0.5 (scratch task).
- `train.py` 2–3 iterations for both tasks, warm start from a `highspeed_run` trot checkpoint, `_jit.pt` and `deploy.yaml` written.

### What to watch

- `Episode_Reward/stance_stroke` rising above 0 (the key signal); negative means legs drag forward on the ground.
- `beyond_roll_speed` rising; `motor_operating_region` near 0.
- Real at-cap speed = `speed_cap_x × (1 − atcap_rel_err)`. Above ~3.5 means the legs are adding speed. (Rolling alone can push the cap to ~4.3 under the relative exam.)
- Score checkpoints in MuJoCo (`--sections start --start-len 100`, 4–5 m/s): look for legs sweeping back while the wheels spin and returning in the air.

### Before committing

The VM's git sees whole-file CRLF diffs. Commit with Windows Git (or `git -c core.autocrlf=true`); `git diff --stat` must show only +228 lines in the three edited files.

### First result: warm run `2026-11-06_08-30-17`, `model_1000` (MuJoCo, flat 100 m from standing)

| Policy | Command | 100 m time | Mean vx | Max roll |
|---|---|---|---|---|
| **stride_warm 1000** | 4.5 | **23.1 s** | **4.32** (cruise 4.4–4.7) | 10.1° |
| stride_warm 1000 | 4.0 | 25.3 s | 3.94 (cruise ~4.1) | 9.3° |
| Manit `p5_student` 2499 | 6.0 | 24.6 s | 4.05 | 4.3° |
| run 2 (rolling) 2800 | 4.0 | 33.3 s | 2.98 | 1.9° |

- Tracks a 4.5 m/s command in MuJoCo, past the 3.87 m/s wheel braking limit: the legs are adding speed. Training numbers agree (cap 4.6, rel_err 0.12, real ~4.0 m/s at iteration 1000).
- The speed ripple and the roll/pitch oscillation are periodic: a stride.
- Watch: a steady roll lean of ~−5.5° (mirror is off, so the trot is asymmetric), and wheel_slip_mean 1.25 (vs 0.29 rolling).

### Checkpoint sweep, warm run (MuJoCo course eval, 100 m flat from standing)

| Checkpoint | Cmd | 100 m | Mean vx | Cruise (read off profile) | Max roll | Lat. dev max |
|---|---|---|---|---|---|---|
| 1000 | 4.5 / 5.0 / 5.5 | 23.1 / 22.4 / 22.4 s | 4.32 / 4.46 / 4.45 | ~4.5 / ~4.65 | 10.1 / 9.8 / 11.5° | 0.09–0.22 m |
| 1500 | 5.5 | 21.8 s | 4.58 | ~4.8–5.0 | 9.4° (lean ~−6°) | 0.15 m |
| **2000** | 4.5 / 5.0 / **5.5** | 23.7 / 22.5 / **21.76 s** | 4.21 / 4.43 / **4.58** | ~4.45 / 4.65 / **4.8 (peaks 4.9)** | 5.9 / 6.8 / **7.3°** (lean ~−4°) | **0.10 m** |
| 2500 | 5.0 | run cut short (viewer closed at 28 m) | — | — | — | — |

- **Best: `model_2000` at a 5.5 command: 100 m in 21.76 s, cruise ~4.8 m/s.** It beats Manit `p5_student` (24.6 s) and submitted 7299 (27.2 s, our eval). It is also the steadiest: least roll lean and drift.
- Above a 5.0 command the cruise saturates at ~4.8–4.9 m/s: the current ceiling.
- Uneven terrain (1500, 5.5 cmd): survives, but slows to ~3.7 m/s, roll ±15°, swings ±0.4 m sideways.
- HARD course at 3 m/s (2500): fine on uneven ground, **fell on the hard blocks** (pitch 55°). Still to run: the normal course with the corridor at 1.0 m/s, and the full leaderboard stability suite.

---

## 10. `highspeed_stride` final results and `highspeed_stride2`

Both stride runs finished (warm 4000 iterations, scratch ~4300): cap frozen at 4.7 m/s, real at-cap speed ~4.1 m/s. `rel_err` ~0.12 was inside its 0.20 bar; at-cap falls ~0.125 were above the 0.08 raise bar. **Falls, not speed, stopped both.**

`highspeed_stride2` (implemented 6 Nov, verified on CPU; `--warm_start` from `highspeed_stride_warm` `model_2000.pt`):

| | Change |
|---|---|
| T1 | above a 3.4 m/s cap: raise the cap while falls < 15% (was 8%), lower only above 25% (was 20%); cap starts at 4.5 |
| T2 | pushes ×(1 − 0.5g) at running commands (`speed_scaled_push_impulse`): 75–125 N at g = 1, unchanged below 3.2 m/s |
| T3 | `stance_stroke` 1.0 → 1.5, `beyond_roll_speed` 1.5 → 2.0 |
| T4 | dash lane 4.5–7.0 m/s |

Verified: obs/actions identical; pushes 150–250 N at a 2 m/s command and 75–125 N at 5 m/s; a window with 12% falls and rel_err 0.10 raises the cap 4.5 → 4.6; warm start loads.

Task `xTerra-Mjlab-Velocity-HighSpeedStride2-Dhav1w-Phase3`, experiment `mjlab/dhav1w_highspeed_stride2`.

Risk: the softer running pushes and the looser fall bar trade some robustness for speed. Run the leaderboard stability suite on its checkpoints.

### `highspeed_stride2` results (run `2026-11-06_13-41-10`, MuJoCo 100 m flat from standing)

| Checkpoint | Cmd 5.5 / 6.0 / 6.5: 100 m | Mean vx (incl. launch) | Cruise (profile) | Max roll | Lat. dev max |
|---|---|---|---|---|---|
| 1500 | 21.4 / 21.2 / 21.1 s | 4.64–4.72 | — | 13.9–15.3° | 0.16–0.27 m |
| 2500 | 21.0 / 20.8 / 20.6 s | 4.74–4.84 | — | 13.5–14.7° | 0.19–0.37 m |
| **3500** | **20.5 / 20.3 / 20.2 s** | 4.85–4.92 | **~5.2–5.3, peaks ~5.4** | 10.0–10.4° (lean ~−7.5°) | 0.12 m |

- `model_3500` cruises **~5.25 m/s**, independent of the command above 5.5: that is its ceiling. Proxy 1 s peak ≈ 5.3; with our ~3% high bias, expect **~5.1 m/s on the leaderboard**, level with the leading team's 5.15.
- Training: cap 6.3, rel_err ~0.22, at-cap falls ~0.18. The faster gait is less stable, and the roll lean grew (−4° on stride_warm 2000 → −7.5°).
- The launch is slow: ~3 m/s in 2 m, then ~15 m to reach cruise. A faster 3 → 5 m/s ramp would cut the 100 m time.
- Next: full stability suite on 3500 (and on stride_warm 2000 as fallback), then Phase A (`claude/beyond-4p8-plan.md`) with mirror augmentation as the priority.

---

## 11. Phase 0: measurements of `stride2/model_3500` and `stride_warm/model_2000`

Run 6 Nov evening, before any stride3 training. Cloud CPU, MuJoCo 3.10.0, the JIT checkpoints in `logs/cluster_trot/`. Two tools:

- the leaderboard proxy `scripts/leaderboard_eval_dhav1w.py` (full suite at a 5.5 m/s throttle; the speed, payload, push, friction and Monte-Carlo scenarios again at 5.0 and 4.8; 8 MC worlds; `--workers 1`);
- a new gait diagnostic, `scripts/stride_diag_dhav1w.py`. It runs the proxy's own rollouts with a physics-rate hook. It records:
  - per-wheel contact, axle velocity and wheel speed;
  - slip split into stance / touchdown / sideways;
  - stroke, gait shares and per-leg posture;
  - launch profile, yaw steps at 3 / 4 / 5 m/s, and 10 cm uneven ground at 4 and 5 m/s.

Results: `analysis/leaderboard/{stride2_3500,stridewarm_2000}_v{5.5,5.0,4.8}/` and `analysis/stride_diag/{stride2_3500,stridewarm_2000}/diag.json`.

### 11.1 Leaderboard proxy

| | 3500 @ 5.5 | 3500 @ 5.0 | 3500 @ 4.8 | 2000 @ 5.5 | 2000 @ 5.0 |
|---|---|---|---|---|---|
| top speed, 1 s (m/s) | **5.20** | 5.07 | 4.99 | 4.84 | 4.66 |
| 100 m (s) | **20.8** | 21.3 | 21.5 | 22.0 | 22.7 |
| 100 m with 10 kg (s) | 22.7 | 23.6 | 24.1 | 23.5 | 24.5 |
| gate scenarios without a fall | 23/23 | 18/18 | 15/15 | 23/23 | 15/15 |
| MC worlds without a fall | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 |
| **self-collision contacts** | **180** | **252** | **240** | **182** | **206** |
| stability | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** |
| min joint-limit margin (rad) | −0.072 | −0.072 | −0.071 | −0.071 | −0.070 |
| CoT (dash) | 0.78 | 0.75 | 0.73 | 0.78 | 0.75 |
| lateral deviation over 100 m (m) | 1.19 | 0.81 | 0.64 | 0.50 | 0.41 |

- **No falls anywhere.** Every gate scenario passes for both checkpoints at every throttle:
  - 250 N pushes at 4.4 m/s recover in ~0.5 s (tilt ≤ 15°);
  - μ 0.4–1.2, 10 kg at the COM corners, curbs, blocks, 10 cm uneven ground, yaw steps and the slalom all pass.
- **Stability fails only on self-collision:** `FR_thigh_collision1 | trunk_front_right_collision`, in MC worlds 02 and 05. Both are right turns (wz −0.26 / −0.59 rad/s) at 3.6–4.1 m/s with 7.4–10.5 kg and the COM 4.5–5.8 cm back.
  - Same pair, same worlds, in both checkpoints.
  - **Lowering the deploy cap does not help** (still there at 4.8). No operating point of these checkpoints passes, so **keep `model_7299` submitted** until a stride3 checkpoint passes.
- **The calves run into their extension stop:**
  - At 5 m/s the RL calf is past its −0.86 rad hard limit 12% of the time, up to 0.07 rad deep (FR 4%, RR 4%, FL 2%).
  - This is the negative joint-limit margin on every high-speed rollout, a hardware risk.
  - `joint_pos_limits` (linear, from 0.9 of the range, weight −1) does not stop it.

### 11.2 Gait (100 m dash at a 5.5 throttle, steady part)

| | 3500 | 2000 |
|---|---|---|
| cruise | 5.18 m/s, 3.68 Hz | 4.82 m/s, 3.48 Hz |
| wheels down: 0 / 1 / 2 / 3+ | 43% / 32% / 25% / 0 | 37% / 41% / 22% / 0 |
| duty FL / FR / RL / RR | 0.21 / **0.14** / 0.23 / 0.24 | 0.16 / 0.21 / 0.22 / 0.25 |
| contact correlation FL–RR / FR–RL | 0.54 / 0.51 | 0.64 / 0.16 |
| mean roll | **−7.1°** | −4.7° |
| hip offset from default, FL / FR / RL / RR (rad) | −0.10 / **+0.40** / −0.13 / **+0.34** | −0.01 / +0.25 / −0.13 / +0.26 |
| stroke (trunk − axle) in stance | 1.6–1.9 m/s | 1.3–1.7 m/s |
| calf above 80% of no-load speed | 25% | 32% |

- **The lean is the right legs tucked under the body.**
  - Hip sign check (MuJoCo kinematics): +0.35 rad on the FR hip moves the FR wheel from y = −0.198 to −0.027 m, almost onto the centre line. −q does the same on the left.
  - So the right legs are tucked 0.3–0.4 rad, the left only 0.1. The roll lean follows, and so does the FR thigh–trunk contact when the robot turns right with a payload.
  - 3500's diagonals are balanced now (0.54 / 0.51). The asymmetry is in posture, not timing.

### 11.3 Slip: the "1.7 m/s" is not stance slip

Per wheel, at 5.18 m/s (3500):

| | FL | FR | RL | RR |
|---|---|---|---|---|
| stance longitudinal slip `\|v_axle − ωR\|` | 0.09 | 0.11 | 0.18 | 0.11 |
| sideways scrub | 0.07 | 0.09 | 0.06 | 0.08 |
| first-contact mismatch, mean | 0.40 | 0.36 | 0.39 | 0.47 |
| first-contact mismatch, p90 | 0.70 | 0.47 | **1.09** | **1.13** |

- The course eval's `wheel_slip_mean` (1.7) is not what the wheels do in stance.
- The loss is at **touchdown**: up to 1.1 m/s on the rear wheels.
- This confirms the plan: a **touchdown-only** term (A3), and no whole-stance slip penalty (that killed the leg push in Soumil's Stage 1).

### 11.4 Yaw at speed (yaw steps ±w, tracked share left / right)

| speed | 3500, w = 0.3 / 0.5 / 1.0 | 2000, w = 0.3 / 0.5 / 1.0 |
|---|---|---|
| 3 m/s | 0.67/0.51, 0.61/0.60, 0.71/0.62 | 0.86/0.49, 0.86/0.74, 0.78/0.65 |
| 4 m/s | 0.63/0.69, 0.59/0.67, 0.49/0.56 | 0.59/0.47, 0.58/0.48, 0.63/0.46 |
| 5 m/s | **0.45/0.55, 0.42/0.56, 0.39/0.43** | 0.40/0.41, 0.40/0.32, 0.45/0.37 |

- No falls.
- 3500 tilts up to 14.7° in a 1 rad/s step at 5 m/s, and keeps a constant yaw drift (−0.05 rad/s at 3 m/s, +0.03 at 5).
- At 5 m/s about 40–55% of the command is tracked: the "weak yaw at speed".

### 11.5 Launch and uneven ground

| | 3500 | 2000 |
|---|---|---|
| 3 m/s reached at | 2.1 m (1.3 s) | 2.4 m (1.4 s) |
| 4 m/s | 4.9 m (2.1 s) | 4.6 m (2.0 s) |
| 5 m/s | **12.2 m (3.7 s)** | never |
| 10 kg: 4.5 m/s at | 14.5 m (4.8 s) | 14.1 m (4.6 s) |
| 10 cm uneven at 4 / 5 m/s: speed, roll max, lateral deviation | 4.28 / 4.94 m/s, 8.7 / 15.9°, 0.64 / 0.75 m | 4.01 / 4.59 m/s, 9.0 / 9.8°, 0.56 / 0.55 m |

- The proxy's uneven scene with its line-holding driver shows no ±1.8 m swing. The swing in the course eval comes partly from that course's driver. Weak yaw at speed is still the lever.

### 11.6 What this changed in the plan

- **New top priority: hardware margins** (both fail the proxy's stability):
  - `hip_tuck`: inward hip beyond 0.2 rad, quadratic, −20;
  - `calf_end_stop`: calves 0.05 rad off the hard stop, −10;
  - `self_collision` −1 → −3.
- Mirror symmetry stays essential. The asymmetry is posture (right legs tucked), so symmetry plus `hip_tuck` attack the same root cause.
- **Correction to the plan doc:** rsl-rl's augmentation reusing the original old log-prob is the *correct* importance weight for the mirrored behaviour policy, not a bug. The real problem is a large policy/behaviour mismatch at a lopsided warm start, so the symmetry is staged (mirror loss first, then augmentation).
- A deploy cap of 4.8 does not fix stability. The fix has to come from training.

---

## 12. stride3 Phases A / B / C: implemented (not trained yet)

All additive: no existing task or term changes behaviour. Verified on CPU:

- config builds;
- 3–4 iteration `train.py` runs of every new task, warm-started (A from a stride2 checkpoint; B from it extended to 16 frames; C from the B run);
- a mechanism check on a built env (yaw envelope, dash lanes, reward signs and values, exam filter, DR ranges, CaT range);
- `tests/test_stride3.py` (4 tests), plus the existing suite (19 pass);
- a 16-frame JIT through the leaderboard harness.

### Phase A: `highspeed_stride3` (`highspeed_stride3_{env,rl}_cfg.py`)

Builds on `highspeed_stride2`. Same network: `--warm_start` from stride2 `model_3500.pt`.

| | Change |
|---|---|
| Y1 | twist → `XTerraStrideVelocityCommand`; yaw rewards track the command clipped to \|vx·wz\| ≤ 2.5 m/s² (`yaw_target`, ~0.5 rad/s at 5 m/s); dash segments 30% straight / 50% inside the envelope / 20% beyond it (target clipped); 25% of dash episodes hold a heading (±30°); dashes also on `random_rough` (4.0–5.5 m/s); yaw tracking ×(1+g) |
| Y2 | `roll_lowpass` −25 (0.5 s EMA of gravity_y, squared, never relaxed) + staged mirror symmetry (runner cfg) |
| Y3 | `touchdown_rim_match` −1.5·g: \|ωR − v_axle\| at each first contact |
| Y4 | `stance_stroke` clip 2 → 3 m/s (weight ×1.5); `calf_speed_reserve` −1.0·g (u0 0.8 of the motor no-load speed); swing 5 → 3 cm |
| Y5 | speed exam on μ ≥ 0.5 and payload ≤ 10 kg robots (`speed_from_tracking_stride3`; falls logged by bucket); fall bars 10% / 20%; ceiling 6 m/s; start cap 5.0 |
| Y6 | running pushes back from half to full size over ~30k env steps while at-cap falls < 10% (`ramped_speed_push_impulse`) |
| Y7 | `tilt_margin` −10: roll/pitch beyond 25° |
| Y8 | at-rest start ramp 1.0 → 0.5 s; `launch_accel` +1.0 in the first 6 s of an at-rest dash |
| Y9 | `hip_tuck` −20, `calf_end_stop` −10, `self_collision` −3 (from 11.1–11.2) |
| Dash | 4.5–6.5 m/s |

RL: `SymmetricVelocityEstimatorPPO` (`rl/symmetric_ppo.py`, mirror maps `rl/symmetry.py` from Manit):

- mirror loss ramped 0 → 0.5 over 200 updates;
- data augmentation from update 300, mirror loss held at 0.1;
- mirrored batches also train the estimator.

`...Stride3NoMirror` is the same env with stock PPO (the ablation).

### Phase B: `highspeed_stride3_hist` (`highspeed_stride3_hist_{env,rl}_cfg.py`)

- **Actor history 6 → 16 frames.** This is an architecture change: input 360 → 960, estimator input 324 → 864.
  - `scripts/mjlab/extend_history.py <ckpt> --to 16` copies the trained first-layer columns onto the newest 6 frames and zeroes the rest.
  - The extended policy is identical: max output difference 1.5e-7 with the real model class.
- **Ground DR:** wheel-contact solref time constant 0.02–0.04 s and rolling friction 0.005–0.02 m (the wheels have `priority="1"`, so theirs are the contact's).
- **Motor strength** ×0.9–1.1 per joint (stall torque and cap).
- **Terrain:** flat 0.30, rough 0.25.
- Symmetry schedule shortened (augmentation from update 50).
- `deploy.yaml` records `history_size: 16`; the leaderboard harness runs the 16-frame JIT.

### Phase C: `highspeed_stride3_cat` (`highspeed_stride3_cat_{env,rl}_cfg.py`)

- Phase B + Constraints-as-Terminations (Chane-Sane et al. 2024), as its expectation (`rl/cat_ppo.py`):
  - a `cat` observation group, read by neither actor nor critic, carries δ = 0.05·clip(max violation, 0, 1) over: motor operating region, calf speed > 90% of no-load, calf stop, tilt > 35°, hip tuck > 0.3 rad;
  - the positive reward is scaled by (1 − δ), and GAE's continuation is (1 − done)(1 − δ).
- Same networks as B, so any 16-frame checkpoint warm-starts it.

### How to run (recommended order)

```bash
# Phase A, two GPUs in parallel (A vs its mirror ablation), ~2000-2500 iterations each
CUDA_VISIBLE_DEVICES=0 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3 --logger tensorboard --device cuda:0 --headless \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride2/phase3/2026-11-06_13-41-10/model_3500.pt
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3NoMirror-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_nomirror --logger tensorboard --device cuda:0 --headless \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride2/phase3/2026-11-06_13-41-10/model_3500.pt

# Phases B and C, two GPUs in parallel, from the best Phase A checkpoint extended to 16 frames
python scripts/mjlab/extend_history.py logs/.../highspeed_stride3/phase3/<run>/model_<N>.pt --to 16
CUDA_VISIBLE_DEVICES=0 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3Hist-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_hist --logger tensorboard --device cuda:0 --headless \
  --warm_start logs/.../model_<N>_h16.pt
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3CaT-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_cat --logger tensorboard --device cuda:0 --headless \
  --warm_start logs/.../model_<N>_h16.pt

# every candidate: full proxy suite + gait diagnostic
python scripts/leaderboard_eval_dhav1w.py --policy <run>/model_<N>_jit.pt --vmax 5.5 --workers 1 --mc 8
python scripts/stride_diag_dhav1w.py --policy <run>/model_<N>_jit.pt --label <name> --vmax 5.5
```

### What to watch

- `Loss/symmetry` falling during the first 300 updates; after augmentation turns on, the KL / learning rate should not collapse.
- `Episode_Reward/roll_lowpass`, `hip_tuck` and `calf_end_stop` → 0.
- `touchdown_rim_match` falling.
- `Curriculum/speed_levels/speed_cap_x` and `atcap_fall_frac`; the falls by bucket (`fall_frac_pl_*`, `fall_frac_mu_*`); `push_relax` reaching 0.
- `stance_stroke` and `beyond_roll_speed` must not drop (speed kept).
- C only: `Loss/cat_delta_mean`. If it stays above ~0.01, the constraints are too tight.
- Acceptance: 23/23 and **0 self-collisions** in the proxy, joint-limit margin ≥ 0, mean roll |·| < 2°, yaw at 5 m/s ≥ 0.8 of a 0.5 rad/s command (inside the envelope), 100 m ≤ 20.5 s.

## 13. stride3 Phase A: training run, evaluations and gait diagnosis

Run: `xTerra-Mjlab-Velocity-HighSpeedStride3-Dhav1w-Phase3`, warm-started from stride2 `model_3500`, on one cluster GPU. Run folder `2026-11-06_21-46-52`, copied locally to `logs/cluster_trot/stride3/`. The NoMirror ablation and Phases B and C were **not run**: with one GPU, A (with mirror) went first.

### 13.1 Training curves

| Iteration | speed_cap_x | atcap_abs_err | atcap_rel_err | atcap_fall_frac | push_relax | Real speed at cap ≈ cap·(1 − rel) |
|---|---|---|---|---|---|---|
| 0 | 5.0 → 4.8 (warm-start dip) | – | – | ~0.05 | 0.5 | – |
| ~650 | 5.9 | ~0.75–1.0 | – | 0.10–0.15 | – | – |
| 1476 | 5.9 (held ~900 iterations: falls above the 10% raise bar) | 0.93 | 0.17 | 0.165 | 0.31 | ~4.9 m/s |
| ~1550 | **6.0 (ceiling)**: at-cap falls briefly under 10% | – | – | ~0.08 | – | – |
| 1746 | 6.0 | 1.14 | 0.20 | 0.115 | 0.28 | ~4.8–4.9 m/s |

- **Falls by bucket.** At iteration 1476, 5–10 kg robots fell 0.20–0.39 and μ < 0.5 robots up to 0.23. By iteration 1746, smoothed, both were about 0.11–0.19, so the heavy robots caught up.
- **Pushes.** `push_relax` advanced slowly (pushes at ~71% of full size) because it only moves while at-cap falls are below 10%. It will probably not reach 0 by iteration 2500.
- **Speed terms held:**
  - `stance_stroke` 0.22–0.27;
  - `beyond_roll_speed` 0.44–0.53;
  - `track_lin_vel_x` 0.84–0.95.
- **Hardware penalties stayed small but did not go to 0:**
  - `hip_tuck` ≈ −0.08, `calf_end_stop` ≈ −0.06, `roll_lowpass` ≈ −0.07;
  - `touchdown_rim_match` ≈ −0.13, `self_collision` ≈ −0.004.
- **Symmetry:**
  - `Loss/symmetry` ≈ 0.0035; estimator mirror loss ≈ 0.009;
  - the schedule reached its final state (augmentation on, coefficient 0.1);
  - action std 0.50.
- **Yaw:** `twist/error_vel_yaw` 1.66–1.84 (summed per episode), with `track_ang_vel_z_lin` ≈ 1.0–1.1.
- **Verdict:**
  - The policy holds about 4.9 m/s at the cap, with ~11% at-cap falls, and has plateaued from about iteration 1500.
  - It was left running to 2500.
  - Checkpoints are to be chosen by the MuJoCo evals, not by the last iteration.

### 13.2 sim2sim, flat, `model_1500` (5.5 m/s command, 30 s, no steering)

`scripts/sim2sim_mujoco_dhav1w.py` crashes with `_rollout() missing ... 'contact_probe'` unless `--analyze` is passed: the probes are only built in analyze mode. Workaround: always pass `--analyze`.

Result:
- displacement (141.3, −10.2) m, mean v = (4.71, −0.34) m/s;
- cruise about 4.8–4.9 m/s; base height 0.52 m.

| | stride2 `model_3500` | stride3 `model_1500` |
|---|---|---|
| Self-collision | FR thigh–trunk (stability FAIL) | **none** |
| Hip margin to stop | FR 329 / FL 816 mrad (right legs tucked) | all four 602–607 mrad |
| Duty L/R | FL 0.21 / FR 0.14 | FL = FR 22%, RL = RR 26% |
| Peak landing force L/R | unequal | 396 = 397 N front, 525 = 527 N rear |
| No wheel down | 43% | 35% |

Mirror symmetry and `hip_tuck` fixed the lopsided gait and the self-collision. Still open:

- **Rear calves go 41–48 mrad past the hard stop.** This improved from 71 mrad but is still a joint-limit FAIL.
- **Open-loop drift of −0.34 m/s.** The robot ended 10 m right after 141 m with no driver.
- **`leg_terrain_contact`** is the largest penalty term (−51).
- **Wheel actuator saturation of 83–97%.** This is by design for the stroke gait, not a failure.

### 13.3 sim2sim, 10 cm uneven, `model_1500` (5.0 m/s command, 22 s)

Result: displacement (96.8, −6.4) m, mean v = (4.40, −0.29) m/s, no fall. But **no visible gait emerges**:

| Signal | Value |
|---|---|
| Wheel contact duty | 23% front, 28% rear; no wheel down 31.6% |
| Liftoffs/s (height detector) | 0.1–0.3 |
| Wheel height oscillation | **1.5–1.8 cm** |
| Body bounce (z, pitch) | dominant at **7.5 Hz**, twice the 3.75 Hz stride |
| Hips | all tucked ~0.18 rad, just under the 0.2 `hip_tuck` limit |
| Calves | 98–101% of no-load speed, 25–70 mrad past the stop |
| `leg_terrain_contact` | largest penalty: knees and shins clip the bumps |

The gait is a **skating skim**, not a trot: contact timing looks like a stride, but the wheels leave the ground by only 1–2 cm. The causes, all from the reward design:

1. **`stance_stroke` ignores swing height**, so the cheapest way to collect it is a tiny, fast skim.
2. **`swing_height` pushes lifts low:**
   - its target went 8 → 5 → 3 cm;
   - it is charged as (peak/target − 1)², so a 6 cm lift costs as much as no lift;
   - the calf reserve and stop penalties discourage the fast calf fold a high step needs.
3. **`trot_gait` checks timing only**, and a 1 cm hop has the same timing as a 10 cm step.
4. **No contact-triggered lift on rough ground.** The riser trigger only exists on the low-speed stairs column.
5. **Hips parked at the `hip_tuck` edge**, giving a narrow track.

### 13.4 Comparison with Soumil's gait work (`soumil_old` notes)

His policy steps cleanly but is slower. We beat his time with a worse gait. The gap is in the reward design, not in history length: his notes and the literature (FLORES, Go2-W, CTBC) agree that 2–12 frames are enough for blind stepping.

What he had that stride3 lacks:

| # | Soumil | stride3 |
|---|---|---|
| 1 | Positive diagonal GaitReward (sync/async), paid while a foot is airborne; `pair_double_lift`; `air_time_variance`. From `hop_vs_walk_diagnosis.md`: with only symmetric per-step penalties, hop or skim is the optimum | Timing-only `trot_gait`; stroke ignores lift |
| 2 | Swing-gated clearance target ~10 cm (reward) | 3 cm target (penalty) |
| 3 | Wheel at zero velocity in swing; Stage 5: wheel held in stance with a bound | Wheel spins throughout |
| 4 | Contact-triggered lift (riser flag, CTBC) on all terrain. CTBC without the trigger: 10 cm success 100% → 60%, 20 cm 86% → 2% | Stairs column only |
| 5 | Light `action_rate`, plus `action_curvature` and delay randomisation (removed his 7.5 Hz buzz) | Heavy penalty stack: `roll_lowpass` −25, `hip_tuck` −20, `tilt_margin` −10, `calf_end_stop` −10, … which pushes towards minimal motion |
| 6 | Mirror-equivariant actor (drift → 0) | Mirror augmentation (drift −0.34 m/s remains) |
| 7 | Bounded energy bonus at low speed | none |
| 8 | Long terrain and stair stages gated on gait quality | Speed-only curriculum (cap to 6 m/s) |

Not to copy: the Stage 5 hold-wheel bound would cap speed well below 4.8 m/s. The clock-teacher plan (`docs/superpowers/plans/2026-11-06-clock-teacher-distilled-student.md`) was not available locally and is not included here.

For reference, Manit's training log read 0.53 abs and 0.09 rel. The command used is abs/rel ≈ 5.9 m/s, so his real speed ≈ 5.9 − 0.53 ≈ 5.35 m/s (training number; MuJoCo usually reads lower).

### 13.5 Proposed next task: `HighSpeedStride3Gait` (not implemented)

Warm-start from stride3 `model_1500` or `model_1700`. Same network, so the deploy contract is unchanged. Rewards and events only:

- **Gait reward:** positive diagonal GaitReward, gated on airborne, weighted ×(1 − 0.5g).
- **Clearance:** a reward during swing, with a target of 8 cm at low speed falling to 4 cm at g = 1. `swing_height` becomes a floor, terrain-relative.
- **Timing:** `trot_gait` pays only when the swing wheel clears ≥ 4 cm.
- **Alternation:** `pair_double_lift` and `air_time_variance`.
- **Contact trigger:** riser/CTBC lift on the rough and obstacle columns.
- **Wheel:** zero velocity in swing, below 3.2 m/s only.
- **Smoothness:** `action_rate` halved, plus `action_curvature` and a 0–2 step action delay.
- **Joint limits:** `hip_tuck` limit 0.2 → 0.1 rad; `calf_end_stop` −10 → −30.
- **Guard:** keep the speed exam to protect 4.8 m/s.

Expected cost: cruise of about 4.5–4.8 m/s with a visibly stepping gait.

Pending:
- the leaderboard eval of `model_1400` / `model_1500` / later checkpoints (`--vmax 5.5`);
- the course uneven section at 5.0 and 6.0 m/s;
- the Phase B / C runs.

---

## 14. `highspeed_stride3_gait`: Soumil's crucial changes on top of stride3 (implemented, verified on CPU, not trained)

Why, and the full comparison with `soumil_old`: `docs/soumil_gap_analysis.md`.
That doc also corrects 13.3: `model_1500` swings its wheels ~4–4.5 cm per
stride (the 1.5–1.8 cm was the standard deviation of wheel height), and the
mirror wrapper keeps its trot, speed and launch while cutting the drift.

### 14.1 What changed

All additive. Same observations, actions, network and `deploy.yaml` contract
as stride3, so stride3 `model_1500` warm-starts both tasks.

| | Change |
|---|---|
| M1 | **Mirror-equivariant actor** (`actor.mirror = True`), Soumil Phase3 Stage 4: task `...Stride3GaitMirror...` (main) |
| M2 | stride3's mirror augmentation at its final stage from update 0: task `...Stride3Gait...` (ablation of M1) |
| G1 | `swing_height` cost → `swing_clearance` (+3.0 × g): pay `clip(peak / 6 cm, 0, 1)` per touchdown, terrain-relative, swings ≥ 40 ms only |
| G2 | `stance_stroke_cleared` (backward stroke × `0.5 + 0.5·clip(last swing / 5 cm)`), `trot_gait_cleared` (× mean `clip(last swing / 5 cm)`) |
| G3 | `energy_eff_run` (+0.25 × g): bounded tracking-gated CoT bonus at speed, `exp(−CoT/0.8)` |
| G4 | `calf_end_stop` −10 → −30; `hip_tuck` limit 0.2 → 0.15 rad |
| E1 | `entropy_coef` 0.008 → 0.003 (std cap 0.5 unchanged) |
| T1 | `scripts/mirror_policy.py`: post-hoc mirror wrapper for any JIT export |
| T2 | `scripts/stride_diag_dhav1w.py`: swing lift per wheel, `vy_mean`, **gait gate** (lift p50 ≥ 5 cm on the dash and 10 cm uneven, \|vy\| ≤ 0.1 m/s, \|roll\| ≤ 2°, no falls, no self-contacts) |

G1–G3 are scaled by the speed gate g (0 below a 3.2 m/s command): rolling,
stairs and low speed see exactly the stride3 rewards.

Files: `config/dhav1w/highspeed_stride3_gait_{env,rl}_cfg.py`, additions to
`mdp/rewards.py` (`swing_peak_state`, `clearance_quality`, `swing_clearance`,
`stance_stroke_cleared`, `trot_gait_cleared`) and `config/dhav1w/__init__.py`,
`scripts/mirror_policy.py`, `scripts/stride_diag_dhav1w.py`,
`tests/test_stride3_gait.py`.

### 14.2 Verification (cloud CPU, 7 Nov)

- `tests/test_stride3_gait.py` (4) + `tests/test_stride3.py` (4): 8 passed.
  Covers clearance pay and saturation, the 40 ms flicker rule, per-step
  caching and episode reset, exact mirror equivariance.
- Both registered configs load with the intended final values (diffed
  against stride3: only the G1–G4 terms and E1/M1/M2 differ).
- `train.py` 3–4 iterations, 32 envs, `--warm_start` stride3 `model_1500`,
  both tasks: exit 0. The GaitMirror run's `model_N_jit.pt` is exactly
  equivariant (error 0.0) and `agent.yaml` records `mirror: true`.
- Reward probe and mirror sim2sim results: `docs/soumil_gap_analysis.md` §6.

### 14.3 How to run

On the cluster, the stride3 donor is
`logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3/phase3/2026-11-06_21-46-52/model_1500.pt`
(local copy: `logs/cluster_trot/stride3/2026-11-06_21-46-52/`).

```bash
# Two GPUs in parallel: main (mirror actor) and its ablation (augmentation), 2000 iterations each
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_mirror --logger tensorboard --device cuda:0 --headless \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3/phase3/2026-11-06_21-46-52/model_1500.pt
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3Gait-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait --logger tensorboard --device cuda:1 --headless \
  --warm_start logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3/phase3/2026-11-06_21-46-52/model_1500.pt

# Every candidate checkpoint (every ~200 iterations): gait gate, then the proxy
python scripts/stride_diag_dhav1w.py --policy <run>/model_<N>_jit.pt --label gaitm_<N> --vmax 5.5
python scripts/leaderboard_eval_dhav1w.py --policy <run>/model_<N>_jit.pt --vmax 5.5 --workers 1 --mc 8
```

One GPU: run only the GaitMirror task.

### 14.4 What to watch

- `Episode_Reward/swing_clearance` rising; `stance_stroke` and `trot_gait`
  first dip slightly (gated by clearance), then recover as the swings rise.
- `Curriculum/speed_levels/speed_cap_x`, `atcap_abs_err`, `atcap_fall_frac`:
  the cap should stay at 5.5–6.0. If it falls below 5.0 for more than ~300
  iterations, the clearance is costing too much speed: halve
  `_SWING_WEIGHT` or set `_STROKE_FLOOR` to 0.7.
- `Policy/std/*`: with entropy 0.003 the leg std should come down from the
  0.5 cap; at-cap falls should drop with it (Soumil's Stage 2 finding).
- `calf_end_stop` and `hip_tuck` → 0; `leg_terrain_contact` falling as the
  terrain rows rise.
- Acceptance: `stride_diag` gait gate PASS; proxy 23/23 with 0 self-contacts
  and joint-limit margin ≥ 0; 100 m ≤ ~22.3 s (`model_1500`: 21.8 s in
  `stride_diag`); keep `model_7299` submitted until one passes.

---

## 15. `highspeed_stride3_gait`: results, strengths and weaknesses (7 Nov)

Both tasks of section 14 trained on the cluster, 2000 iterations each, warm-started from stride3 `model_1500`:

| Task | GPU | Run folder |
|---|---|---|
| `xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3` (main) | 2 | `highspeed_stride3_gait_mirror/phase3/2026-11-07_03-07-23` |
| `xTerra-Mjlab-Velocity-HighSpeedStride3Gait-Dhav1w-Phase3` (aug) | 3 | `highspeed_stride3_gait/phase3/2026-11-07_03-07-24` |

Local copies are in `logs/cluster_trot/gait/` (all `_jit.pt` exports plus `params/`). Training finished with the speed cap at the 6.0 m/s ceiling and an at-cap absolute error of ~1.0 m/s (real speed at the cap ≈ 5 m/s); stride3 had 1.14 at iteration 1746. All evals below are MuJoCo on Rith's PC and use `model_1999_jit.pt` unless noted.

### 15.1 Leaderboard proxy

`scripts/leaderboard_eval_dhav1w.py --vmax 5.5 --workers 1 --mc 8`, results in `analysis/leaderboard/2026-11-07_03-07-2{3,4}__model_1999_jit/`.

| | **mirror 1999** | aug 1999 | Soumil 7299 (submitted, cap 4.0) | stride2 3500 |
|---|---|---|---|---|
| Top speed, 1 s average | **4.88 m/s** | 4.62 | 3.80 | 5.20 |
| 100 m, no payload / 10 kg at +14 cm | **21.6 / 21.7 s** | 23.0 / 24.2 | 27.2 / 29.3 | 20.8 / 22.7 |
| Top speed with 10 kg | 4.90 | 4.37 | 3.54 | 4.82 |
| Time to 90% of top speed | 2.34 s | 2.54 | 1.66 | 2.94 |
| Max lateral deviation over 100 m | **0.03 m** | 0.17 | 0.20 | 1.19 |
| CoT on the dash (no payload / 10 kg) | 0.68 / 0.51 | 0.69 / 0.51 | lower (CoT score 0.65) | 0.78 / 0.56 |
| Max trackable constant speed (within 10%) | 5.0 m/s | 4.5 | 4.0 | 5.0 |
| Stability gate | **PASS 23/23** | PASS 23/23 | PASS | FAIL |
| Monte-Carlo worlds without a fall | 8/8 | 8/8 | 8/8 | 8/8 |
| Self-collision contacts | **0** | 0 | 0 | 180 |
| Min self clearance | 0.026 m | 0.045 | 0.033 | |
| Min joint-limit margin | −0.053 rad | −0.027 | −0.028 | −0.072 |
| Max leg torque-saturation fraction | 0.19 | 0.15 | 0.02 | 0.26 |
| Action power above 10 Hz | 0.17 | 0.11 | 0.13 | 0.23 |
| Push at 4.4 m/s: tilt / recovery | 8–10° / 0.34–0.42 s | 9–10° / 0.40–0.46 s | | 8–15° / 0.46–0.52 s |
| Yaw at 2.6 m/s, w = 0.5: left / right tracked | **0.73 / 0.73** | 0.60 / 0.64 | 0.68 / 0.93 | 0.63 / 0.61 |
| Yaw drift | 0.00 rad/s | 0.00 | 0.06 | −0.03 |
| Score components: speed / CoT / tracking / yaw at speed / disturbance / hardware | 1.00 / 0.40 / 0.88 / **0.80** / 1.00 / 0.14 | 1.00 / 0.38 / 0.80 / 0.74 / 1.00 / 0.26 | 0.95 / 0.65 / 0.92 / 0.64 / 1.00 / 0.45 | 1.00 / 0.28 / 0.90 / 0.69 / 1.00 / 0.00 |
| Sim score (our weights) | 80.6 | 79.5 | 82.4 | 0 (gated) |

Low-speed tracking (mirror):

- lateral 0.5 m/s → 0.31 achieved;
- yaw 0.5 rad/s → 0.26;
- yaw 1.0 rad/s → 0.64;
- vx 1 m/s with yaw 0.5 rad/s → 0.98 m/s and 0.42 rad/s.

### 15.2 Gait (`scripts/stride_diag_dhav1w.py --vmax 5.5`)

Results in `analysis/stride_diag/gait{mirror,aug}_1999/diag.json`. Wheel lift per swing is the p50 over swings that last at least 40 ms.

| | stride3 1500 | **mirror 1999** | aug 1999 |
|---|---|---|---|
| Flat dash: cruise / stride / flight share | 4.95 m/s / 3.83 Hz / 37% | 4.87 / 3.91 / 41% | 4.60 / 3.77 / 36% |
| Wheel lift, flat dash | 4.5 cm | **4.8** (FL 4.7, FR 4.8, RL 4.8, RR 4.9) | 4.5 |
| Wheel lift, 10 cm uneven at 4 m/s | | 2.9 | 3.4 |
| Wheel lift, 10 cm uneven at 5 m/s | 4.0 | **4.7** | 4.2 |
| Wheel lift, 10 kg dash | 3.2 | **4.4** | 3.4 |
| Dash: mean roll / mean vy / max lateral deviation | | 0.0° / 0.000 / 0.03 m | 0.0° / −0.005 / 0.17 m |
| Launch to 4 / 4.5 m/s | | 1.73 / 2.58 s | 2.26 / 4.0 s |
| Calf above 80% of no-load speed | 25% (stride2) | 20% | 16% |
| Yaw at 5 m/s, w = 0.5 / 1.0, tracked | ~0.45–0.55 | 0.49 / 0.43–0.45 | 0.47–0.48 / 0.42–0.43 |
| Yaw at 4 m/s, w = 0.5, tracked | | 0.67 | 0.55 |
| Gait gate | | FAIL, only on lift < 5 cm (flat, uneven) | FAIL, same |

The gate's 5 cm bar was set above `model_1500` on purpose. Every other check passes: no falls, no self-contacts, |vy| ≤ 0.1, |roll| ≤ 2°.

### 15.3 Course evaluations (`scripts/eval_course_dhav1w.sh`)

`eval_course_dhav1w.py` now also records `vx_peak_1s` (best 1 s average) and `vx_max`, per run and per section. Outputs are in `analysis/{flat100,uneven100,mixed100,hs_dhav1w_course}/`.

| Course | Command | stride3 1500 | **mirror 1999** | aug 1999 |
|---|---|---|---|---|
| Flat, 104 m (`--sections start finish --finish-len 100`) | 6.0 | | 22.1 s, top 4.93 m/s, lateral RMS 1 cm | |
| 10 cm bumps, 108 m (`--sections start uneven finish --uneven-len 100 --uneven-height 0.10`) | 5.0 / 5.5 / 6.0 | 32.9 / 32.8 / 31.9 s, top ≤ 4.17 | **28.9 / 29.0 / 28.7 s**, top 4.10–4.27, lateral RMS 0.12–0.16 m | 33.0 / 27.6 / 26.7 s, top up to 4.83, lateral RMS up to 0.46 m |
| 50 m bumps + 50 m of 10 cm blocks (density 0.2) | 6.0 | | finished, 31.5 s; roll up to 31° on the blocks | |
| Full course, blocks and bumps at 10 cm, corridor 1.5 m/s | 5.0 | | **finished, 53.8 m in 22.6 s**, push recovery 0.2 s, drop pitch 30° | |
| Standard course (blocks 10–20 cm) | 4.0 | falls at blocks, 14.7 m | stuck in the corridor, 43–44 m | falls in the corridor, 46 m |
| Standard course | 5.0 | falls at blocks, 13.3 m | 43 m; blocks roll 39°, pitch 44° | falls in the corridor, 44 m |
| Standard course | 6.0 | "finished" by driving around the hurdles (invalid) | falls at blocks, 17 m | falls at blocks, 16 m |

On 10 cm bumps `model_1500` drops to ~3.3–3.4 m/s, which is rolling, with wheel slip 0.32. The mirror run keeps striding at ~3.8 m/s, with wheel slip ~1.0 from touchdowns and flight.

Mirror checkpoints on the standard course:

| Checkpoint | 4 m/s | 5 m/s |
|---|---|---|
| 1800 | stuck in the corridor, 44.6 m | stuck at the stairs, 19.6 m |
| 1900 | finished, but rolled 56° on the blocks | stuck at the blocks, 14.1 m |
| 1999 | stuck in the corridor, 44.4 m | through blocks, stairs and drop to the hurdles (run stopped by closing the viewer) |

1999 is the steadiest. Neither 1800 nor 1900 has been through the leaderboard proxy.

Flat 6 m/s command in `eval_policy_dhav1w.py` (22 s, `analysis/dash6/gaitmirror_1999/`):

- steady speed 4.91 m/s, 102.9 m in 22 s;
- vy 0.002 m/s;
- pitch and roll RMS about 0.6–0.7°; body-height standard deviation 4 mm;
- CoT 0.74.

Invalid run: `analysis/sim2sim/dhav1w_dhav1w_2026-11-07_03-07-23_*` ("FAIL, −88 m/s"). It used `xmls/dhav1w.xml`, which has no floor, so the robot fell through. For a valid run, use `--model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml`.

### 15.4 Strengths over the earlier models

1. **The first fast policy that passes the stability gate.** It has 23/23, 0 self-contacts and 8/8 Monte-Carlo worlds. It runs 100 m in 21.6 s against 27.2 s for `model_7299`, about 5.6 s faster. Stride2 `model_3500` was 0.8 s faster but failed on self-collision.
2. **The payload costs no speed.** It runs 100 m in 21.7 s with 10 kg (7299: 29.3 s, stride2: 22.7 s). Its wheel lift with 10 kg is 4.4 cm, against 3.2 cm for stride3 `model_1500`.
3. **It goes straight and is symmetric.**
   - The maximum lateral deviation over 100 m is 3 cm (7299: 20 cm; stride2: 1.19 m), and yaw drift is 0.
   - Left and right turns are tracked equally (0.73 / 0.73), where 7299 was 0.68 / 0.93.
   - This is the mirror-equivariant actor's effect.
4. **It has the best yaw-at-speed score of any model:** 0.80, against 0.64 for 7299 and 0.69 for stride2.
5. **It recovers better from pushes.** A 250 N push at 4.4 m/s tilts it 8–10° and it recovers in 0.34–0.42 s (stride2: up to 15° and 0.52 s).
6. **It is better on rough ground.**
   - It keeps striding over 10 cm bumps instead of falling back to rolling: 100 m in 28.7–29.0 s, against 31.9–32.9 s.
   - Its wheel lift there is 4.7 cm, against 4.0.
   - It finished the full course with 10 cm blocks and bumps at a 5 m/s command, and a 100 m run of 50 m bumps plus 50 m blocks.
   - It reaches 3× further than `model_1500` on the standard course.
7. **It is smoother and more efficient than stride2.**
   - Torque saturation is 0.19, against 0.26.
   - High-frequency action power is 0.17, against 0.23.
   - CoT is 0.68, against 0.78.
   - The flat-ground body motion is very steady: about 0.6–0.7° pitch and roll RMS, and 4 mm height standard deviation.

### 15.5 Current weaknesses

1. **The calf joint margin is −0.053 rad.** The calves still briefly go past their hard stop; 7299 reaches −0.028 and the aug run −0.027. This is why the hardware component is only 0.14, and it is the main real-robot risk. `calf_end_stop` at −30 halved the violation from `model_1500`, but did not remove it.
2. **Top speed plateaus at ~4.9 m/s.** A 6 m/s command still gives 4.9 m/s, while the leader is at 5.15 and the xTerra baseline at 5.54. The launch to 90% of top speed takes 2.34 s, against 1.66 s for 7299.
3. **Steering is weak.**
   - Yaw at 5 m/s is ~45–49% tracked.
   - In place, a 1.0 rad/s yaw command gives 0.64 and a 0.5 m/s lateral command gives 0.31.
   - The tracking component is 0.88, against 0.92 for 7299.
4. **Tall obstacles at speed are marginal.**
   - 10–20 cm blocks at 5 m/s reach 39° roll and 44° pitch; at a 6 m/s command it falls on them.
   - The 30 cm drop pitches it 24–30°.
   - The 90° corridor turn at 4 m/s ends the course run. That turn is outside the trained 2.5 m/s² lateral-acceleration envelope.
5. **CoT is higher than 7299's,** which mostly rolls (CoT component 0.40 against 0.65).
6. **The standing posture error is 0.11 rad,** against 0.06 for 7299.
7. **Robustness varies between checkpoints.** 1800 got stuck at the stairs and 1900 rolled 56° on the blocks. Use 1999.

### 15.6 Next

- **Submit `gait_mirror/model_1999_jit.pt`:**
  - set `deploy.yaml` `lin_vel_x` to the trained top command (5.5);
  - check the remaining contract fields;
  - keep 7299 as the fallback.
- **Next training round** (warm start from 1999):
  - calf stop as a constraint (CaT, or the 16-frame Phase C);
  - a wider yaw and lateral command share at speed and at rest;
  - speed past 4.9 m/s;
  - optionally, tall blocks in the dash lanes.

---

## 16. Sim gap: wheel contact type (condim 6 in the evaluator, 3 in training)

### 16.1 Finding (team, 7 Nov)

- **The evaluator's wheels.** `scripts/sim2sim_mujoco_dhav1w.py` loads `xmls/dhav1w.xml` as written. Each wheel collision geom there has `condim="6" friction="0.8 0.02 0.01"`: sliding friction, twisting friction, and rolling resistance of 0.01 m.
- **Training's wheels.** mjlab builds the robot through `get_dhav1w_robot_cfg()`, and its `FULL_COLLISION` overwrites the wheels with condim 3 (sliding only), friction 0.6 and solimp width 0.023.
- **Size of the drag.** 0.01 m of rolling resistance on a 0.086 m wheel is a drag of ~12% of the load, about 26 N for the 22.9 kg robot.
- **Single-factor sweep** on `model_9799` (`scripts/sim_gap_sweep.py`, 5 m/s command, 30 s, flat):
  - as scored: 4.65 m/s (100 m 22.46 s);
  - solver differences (timestep, integrator, impratio, iterations): 4.64–4.66 m/s, so no effect;
  - friction 0.6 or a softer contact alone: no effect;
  - **wheel condim 6 → 3: 5.79 m/s (100 m 18.46 s)**, which matches mjlab's ~5.75 m/s.
- **Fix:** train or fine-tune with the evaluator's wheel contact (condim 6, friction 0.8/0.02/0.01, solimp width 0.001). Leave the evaluator and the robot file untouched.

### 16.2 Smoke test: does mjlab / MuJoCo-Warp accept condim 6? (Claude, cloud CPU)

Script: `/tmp/claude-0/probe/condim6_test.py` (not committed). It builds the `xTerra-Mjlab-Velocity-HighSpeedStride3GaitMirror-Dhav1w-Phase3` training env and replaces the wheel entries of the robot's `CollisionCfg` with `dataclasses.replace(..., condim={wheel: 6}, friction={wheel: (0.8, 0.02, 0.01)}, solimp={wheel: (0.9, 0.95, 0.001)})`.

| Check | condim 3 (today) | condim 6 (evaluator values) |
|---|---|---|
| Compiled `geom_condim` (MjModel and Warp model) | 3 | **6** |
| Compiled `geom_friction` | 0.6 / 0.02 / 0.01 | **0.8 / 0.02 / 0.01** |
| Compiled solimp width | 0.023 | **0.001** |
| Build errors / contact-overflow warnings | none | none |
| Solver options | timestep 5 ms, elliptic cone, impratio 10, 10 iterations | unchanged |
| Time per policy step, 128 envs, CPU | 4.28 s | 4.67 s (**+9%**) |

**Conclusions:**

- condim 6 works in mjlab 1.5.3 / MuJoCo-Warp 3.10.0.3 at about 10% extra cost, so fine-tuning with it is practical.
- Training already carried the 0.02 / 0.01 coefficients; condim 3 simply never used them.

**Not measured yet:** the same policy's speed in mjlab with and without the drag. The first attempt is invalid: `XT_PLAY_FLAT` and `XT_PLAY_CMD` were set inside the script, after the task registry had already built the play config at import time. They must be set in the shell, before Python starts.

### 16.3 Consequences for earlier results

- **All MuJoCo evaluations already include the drag:** leaderboard proxy, `stride_diag`, `eval_policy`, the course evals and sections 11–15. Comparisons between policies stand, and the proxy matched the leaderboard (7299: 3.80 vs 3.7 m/s).
- **mjlab training-log speeds are ~1.1 m/s optimistic:**
  - "speed cap 6.0 with abs error 1.0" meant ~5 m/s in mjlab, and ~4.9 m/s in the evaluator, measured;
  - the rolling ceiling of ~3.3 m/s in the evaluator (vs 3.44 m/s from the wheel spec) is partly this drag.
- **The real field run:** tyres on grass have rolling resistance of a similar size, so training with it is also closer to the real run.

### 16.4 Next

1. Rerun the speed check with the variables set in the shell, to confirm the drop in mjlab:

   ```bash
   XT_PLAY_FLAT=1 XT_PLAY_CMD=5.0,0,0 python3 condim6_test.py base roll <jit>
   XT_PLAY_FLAT=1 XT_PLAY_CMD=5.0,0,0 python3 condim6_test.py eval roll <jit>
   ```

2. A fine-tune task (new `*_env_cfg.py`; `dhav1w_constants.py` is left untouched) that sets the evaluator's wheel contact on the robot entity:
   - randomize rolling friction over 0.005–0.015 m and sliding friction over the existing range;
   - warm-start from `gait_mirror/model_1999` (or `model_9799`);
   - expect training speed to drop from ~5.75 to ~4.7 m/s at first, then recover in the evaluator.

3. Combine with the open weaknesses from section 15.5 (calf stop, yaw at speed).

---

## 17. Session handoff notes (7 Nov)

Things a new Claude session (or teammate) would otherwise miss. The full handoff is the project doc `claude/context.md` (machines, env names, paths, commands, traps).

- **The Claude cloud workspace is wiped between sessions.** Gone are:
  - the smoke-test script `condim6_test.py` (section 16.2);
  - the installed packages (torch 2.13.0, mjlab 1.5.3, mujoco 3.10.0, mujoco-warp 3.10.0.3, warp-lang 1.15.0, rsl-rl-lib 5.4.0);
  - the repo copy that was bundled there for CPU tests.

  A new session has to rebuild that environment. `download.pytorch.org` is blocked, and PyPI downloads run at ~330 kB/s per connection. The steps that worked (resolve with `pip --dry-run --report`, download the wheels with parallel ranged `curl`, then install offline) are in `claude/context.md` section 2. The condim 6 speed check (section 16.4) still has to be rewritten and rerun, preferably as a script under `scripts/`.
- **Soumil's clock-teacher plan was never read.** `docs/superpowers/plans/2026-11-06-clock-teacher-distilled-student.md` exists only on GitHub (pushed after our last fetch of `soumil_old`). The private repo couldn't be reached from the cloud: GitHub API 403, raw 404. To read it, `git fetch origin soumil_old` on the PC or cluster, then `git show origin/soumil_old:docs/superpowers/plans/2026-11-06-clock-teacher-distilled-student.md`. It's still open work (`docs/soumil_gap_analysis.md` sections 4–5).
- **`model_9799` is known only from the team's sim-gap message** (section 16.1): 4.65 m/s in the evaluator, 5.79 m/s with condim 3, about 5.75 m/s in mjlab. Its run folder, task and branch aren't recorded here. Add them when known, since it's a candidate warm start for the condim 6 fine-tune alongside `gait_mirror/model_1999`.

---

## 18. `highspeed_stride3_gait_eval`: ❌ failed experiment (7–8 Nov)

Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitEval-Dhav1w-Phase3` (CHANGES.md §9; plan: project doc `claude/next-run-plan.md`), warm-started from gait mirror `model_1999`. One run that combined:
- the evaluator's wheel contact (condim 6, rolling 0.01 m);
- rolling-friction, contact-softness and motor-strength randomisation;
- CaT on calf stop, hip tuck, tilt, motor region and calf speed (p_max 0.05);
- forward tracking ×(1 + 1.5g) with its std cap 2.8 → 1.2 m/s;
- yaw envelope 3.0 m/s²;
- lr 1e-4.

It ran on cluster GPU 1 (`~/rith-hsl`, run `2026-11-07_18-48-54`) and was stopped at about iteration 2100.

**Result.** The proxy gave `model_1900` 4.79 m/s top and 22.4 s over 100 m, against 4.88 m/s and 21.6 s for the donor, and 23/23 on the gate. But **from standstill, a 2.0–3.5 m/s command leaves the robot almost still** (0.02–0.13 m/s): every yaw-at-speed, slalom and 2 m/s uneven test stalled, and the yaw-at-speed score fell from 0.80 to 0.30. The viewer confirms it. Only the calf margin improved (−0.053 → +0.084 rad). Full table: CHANGES.md §9.

**Likely cause (not isolated).** CaT with the motor-region and calf-speed constraints makes a hard launch lose most of its future value (0.95 per violating step), while standing still loses nothing. Only the large speed-gated rewards above about 3.7 m/s make launching worth it.

**Lessons:**
- Never gate on 23/23 alone; check that `vx_mean` follows the command in every sweep and yaw scenario.
- Change one or two things per run.
- If CaT is used again, keep it to calf stop, hip tuck and tilt with p_max ≤ 0.02.
- `model_1999` stays the candidate.

---

## 19. `highspeed_stride3_gait_sprint` `model_700`: results, analysis and why it works (8–9 Nov)

Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint-Dhav1w-Phase3` (CHANGES.md §10).
- Warm-started from gait mirror `model_1999` with lr 1e-4.
- Run `2026-11-08_02-44-08` on the cluster (`~/rith-hsl`, GPU 3), stopped after ~2400 iterations.
- Local copies: `logs/cluster_trot/gait_sprint/`.
- **`model_700` is the submission candidate** and `model_1000` the backup. Before submitting, set `deploy.yaml` `lin_vel_x` to `[-1.0, 5.5]`: the run wrote `[-1.0, 4.6]`, its starting cap.

### 19.1 Leaderboard proxy

Run: `scripts/leaderboard_eval_dhav1w.py --vmax 5.5 --mc 8`. Results in `analysis/leaderboard/gait_sprint__model_700_jit/`. The proxy uses xTerra's MuJoCo model unmodified (condim-6 wheels).

| | gait mirror 1999 (previous best) | **gait_sprint 700** | 10 kg at +14 cm (700) |
|---|---|---|---|
| Top speed, 1 s average | 4.88 m/s | **5.79 m/s** | 5.37 m/s |
| 100 m from standing | 21.6 s | **18.7 s** | 20.1 s |
| Average over 100 m | 4.63 m/s | **5.34 m/s** | 4.99 m/s |
| Time to 90 % of top speed | 2.34 s | 3.42 s | 3.02 s |
| Max lateral deviation | 0.03 m | 0.23 m | 0.13 m |
| CoT (dash) | 0.68 | 0.70 | 0.52 |
| Stability gate | 23/23 | **23/23** | – |
| Monte-Carlo worlds without a fall | 8/8 | **8/8** | – |
| Stall guard (`scripts/stall_guard.py`) | PASS | **PASS** | – |
| Self-contacts / min self clearance | 0 / 0.026 m | 0 / 0.026 m | – |
| Min joint-limit margin | −0.053 rad | **−0.007 rad** | – |
| Max leg torque saturation | 0.19 | 0.39 | 0.28 |
| Push 250 N at 4.4 m/s: tilt / recovery | 8–10° / 0.34–0.42 s | 13° / 0.36–0.42 s | – |
| Friction 0.4 / 0.6 / 1.2 | – | 4.85 / 4.95 / 4.99 m/s, no falls | – |
| Score components: speed / CoT / tracking / yaw at speed / disturbance / hardware | 1.00 / 0.40 / 0.88 / 0.80 / 1.00 / 0.14 | 1.00 / 0.38 / 0.95 / 0.71 / 1.00 / 0.17 | – |
| Sim score (our weights) | 80.6 | 80.3 | – |

Forward sweep, constant command from standstill (achieved m/s):

| Command | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.25 | 3.5 | 3.75 | 4.0 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 700 | 0.51 | 1.10 | 1.72 | 2.33 | 2.83 | 3.25 | 3.67 | 4.03 | 4.32 | 4.59 | 5.08 | 5.39 |

Low-speed tracking:
- lateral 0.5 m/s → 0.39;
- yaw 0.5 / 1.0 rad/s in place → 0.34 / 0.80;
- 1 m/s with 0.5 rad/s → 1.07 / 0.44.

Yaw at 2.9–3.0 m/s: 0.55 / 0.62 tracked, symmetric left and right, no drift.

### 19.2 100 m courses (`scripts/eval_course_dhav1w.sh`, 5.5 m/s command, `scripts/course_summary.py`)

Videos: `analysis/course100/sprint700_{flat,uneven,blocks}/videos/course_5.5.mp4`.

| Course (seed 0) | Time | Average | Top (1 s) | Roll / pitch max | Lateral | Notes |
|---|---|---|---|---|---|---|
| Flat, 104 m | **19.3 s** | 5.38 m/s (**5.64** over the 100 m section) | 5.79 m/s | 4° / 4° | 5 cm max, 2 cm RMS | 1999: 22.1 s, 4.69 average |
| 10 cm uneven, 108 m | **26.6 s** | 4.05 m/s (4.13 on the bumps) | 4.69 m/s | 21° / 13° | 0.96 m max, 0.36 m RMS | 1999: 28.7–29.0 s, 0.12–0.16 m RMS |
| 10 cm random blocks, 108 m (density 0.35) | 34.0 s | 3.17 m/s | 5.58 m/s | **53° / 32°** | **6.9 m max**, 37 % of the section outside the block strip | "bypassed" |

### 19.3 Training numbers vs evaluator numbers

| Source | Speed |
|---|---|
| Training, fleet at the cap (iteration ~720): cap 6.0, abs err 1.0, rel err 0.18 | ~4.5 m/s average in the high band |
| Proxy dash (nominal robot, flat, straight) | 5.79 m/s top, 5.34 m/s average over 100 m |
| Expected on the real leaderboard (the proxy reads ~3 % high) | ~5.6 m/s |

The physics is now the same in both: training uses `EVAL_COLLISION`, and Soumil measured 4.66 m/s for `model_9799` in mjlab against 4.65 in the evaluator. The ~1.1 m/s gap comes from the training conditions:
- payload up to 10 kg;
- friction ≥ 0.5;
- 150–250 N pushes;
- rough-ground and turning dashes.

The evaluator dash is a clean, straight, flat run.

### 19.4 Analysis: why 5.79 m/s at a 5.5 m/s command

We checked this for a bug and found none:
- The proxy and the course tests load xTerra's `dhav1w.xml` through `_scene_builder` without changes.
- Top speed is the base's world-frame speed over a 1 s window.
- The flat course confirms it by distance: 103.6 m in 19.3 s.

The overshoot comes from the rewards:
- **`directional_progress`** pays progress up to `cmd_cap_factor` 1.05 × the command, i.e. 5.78 m/s at a 5.5 command.
- **The exp tracking kernel is wide at speed** (std 0.4·|cmd| = 2.2 m/s), so +0.29 m/s costs only ~1.7 % of it.
- **`track_lin_vel_x_lin`** (scale 5) costs ~6 % of its small weight.

The net effect pays about +5 %. Between 3.5 and 4.5 m/s the overshoot reaches 10–17 %, for two reasons:
- the stride rewards (fully on from a 3.5 m/s command) push towards the running gait's natural speed;
- the policy learned its effort level on randomized robots, so the same effort runs faster on a nominal one.

The physics allows the speed. The wheel rim is ≤ 3.87 m/s, and a leg stroke of 1.8–2.2 m/s gives 5.6–6.0 m/s. The flat course's mean wheel slip of 2.5 m/s (body speed − ωR) is that stroke.

### 19.5 What made `model_700` good

| Change (gait_sprint, CHANGES.md §10) | Effect | Evidence |
|---|---|---|
| **Evaluator wheel contact** (`EVAL_COLLISION`: condim 6, rolling 0.01 m) | Training finally sees the braking of loaded wheels, so the policy learns a stronger leg stroke instead of relying on drag-free wheels | gait_eval (§18) got faster on evaluator physics (4.68 → 4.79); Soumil 9799: 5.76 drag-free vs 4.66 real |
| **Speed gate 3.0 → 3.5** (was 3.2 → 4.2) on every gated term | The stride rewards and relaxed penalties apply over the whole sprint range; a 3.5 m/s command was 70 % priced like rolling | Soumil's audit; the cap climbed 4.6 → 6.0 in 450 iterations |
| **Touchdown penalties capped** (`soft_landing` 300 N with fade 0.8; GRF reference 250 N) | A running stride stops costing more than it earns (−0.78 against +0.27 in Soumil's audit) | Soumil 9799 → 11000: 4.65 → 5.12 |
| **`sprint_speed` +2.0** (linear per m/s above 3.0, capped at the command) | A constant gradient for speed where the wide exp kernel is flat | `sprint_speed` 0 → 1.2 per step in training |
| **`wheel_brake` −1e-3** | Charges a grounded wheel for skidding slower than its axle (light, short contacts) | Stayed small (~−0.02); the gait does not brake its wheels |
| **Step-start lane** (15 %, U(1.5, 4.5) from rest, no ramp) | Removed the §18 stall band, but only for ~1000 iterations | 700 and 1000 pass the stall guard |
| **CaT on calf / hip / tilt only, p_max 0.02** | Calf margin −0.053 → −0.007 rad | 1200 and later stall again (below) |
| **Warm start from gait mirror 1999, lr 1e-4** | Kept the mirror-symmetric trot (no yaw drift, symmetric turns) | Drift 0.00 rad/s; yaw left = right |

### 19.6 The other checkpoints

| | 700 | 1000 | 1200 | 1400 | 2200 | 2300 | 2400 |
|---|---|---|---|---|---|---|---|
| Top speed / 100 m | **5.79 / 18.7 s** | 5.58 / 19.3 | 5.66 / 19.2 | 5.82 / 18.8 | 5.77 / 18.9 | 5.53 / 19.7 | 5.54 / 19.6 |
| Stall-guard failures | **0** | **0** | 4 | 1 | 10 | 10 | 9 |
| Joint margin | −0.007 | −0.009 | +0.042 | −0.006 | −0.033 | +0.006 | +0.010 |
| Yaw at speed | 0.71 | 0.76 | 0.32 | 0.73 | – | – | – |
| Blocks: time / roll / off-line | 34.0 s / 53° / 6.9 m | 41.3 / 50° / 4.4 | 37.8 / 38° / 9.3 | 34.1 / 44° / 5.5 | 35.0 / 50° | stuck at 24 m | 35.4 / 25° |

**Speed peaked early.** It was highest at 700 and 1400; the cap sat at its 6.0 ceiling from iteration 450.

**The stall band grew back from 1200 on.** By 2200, from standstill:
- every 2.0–3.5 m/s command fails, some rolling backwards;
- so do the yaw tests and the slalom;
- even curbs at 1 m/s.

That is the same pattern as §18. Only the runs with CaT stalled, and the stall grew as training went on.

### 19.7 Strengths and weaknesses of `model_700`

**Strengths:**
- **Fastest and stable:** 5.79 m/s top, 18.7 s over 100 m, 5.64 m/s held on flat ground with 4° tilt.
- **23/23 and 8/8 MC worlds; stall guard PASS.**
- **Payload:** 20.1 s with 10 kg.
- **Faster than 1999 on 10 cm bumps.**
- **Low-speed tracking 0.95.**
- **Symmetric, drift-free turning.**

**Weaknesses:**
- **Unsafe on 10 cm blocks at 5.5 m/s:** 53° roll, 6.9 m off the line.
- **Drifts up to 0.96 m on bumps.**
- **Overshoots by 5–18 %.**
- **Leg torque saturation 0.39:** no motor-strength randomization in training, so this is a real-motor risk.
- **Launch 3.4 s to 90 %.**
- **Yaw at speed 0.71.**

**Next:** `highspeed_stride3_gait_sprint2` (CHANGES.md §11), warm-started from `model_700`, targets these weaknesses:
- no CaT;
- 25 % step-start lane;
- progress cap 1.0 plus an overspeed penalty;
- lateral-slip penalty;
- lower std and entropy;
- motor and ground randomization;
- block dashes.

---

## 20. `highspeed_stride3_gait_sprint2`: results, what worked, what failed (9 Nov)

Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint2-Dhav1w-Phase3` (CHANGES.md §11), warm-started from gait_sprint `model_700`, 1500 iterations. Checkpoints 100–1400 were evaluated by `scripts/watch_eval_checkpoints.sh`:
- leaderboard proxy + `stall_guard.py`;
- 100 m flat, 10 cm uneven and 10 cm blocks at a 5.5 m/s command (seed 0).

Raw results:
- `analysis/progress_gait_sprint2.txt`
- `analysis/leaderboard/gait_sprint2__model_<N>_jit/`
- `analysis/course100/gait_sprint2_<N>_{flat,uneven,blocks}/`

### 20.1 Proxy (S700 = gait_sprint `model_700`, the donor)

| ckpt | Top | 100 m | 10 kg 100 m | Stall guard | Yaw at speed | Sweep 3.5 / 4 / 5 | Leg sat. | Joint margin |
|---|---|---|---|---|---|---|---|---|
| S700 | **5.79** | **18.7** | 20.1 | PASS | 0.71 | 4.03 / 4.59 / 5.39 | 0.39 | −0.007 |
| 100 | 5.45 | 19.6 | 20.2 | PASS | 0.76 | 3.78 / 4.47 / 5.23 | 0.29 | −0.011 |
| 200 | 5.24 | 20.4 | 21.4 | PASS | 0.80 | 3.63 / 4.20 / 4.93 | 0.18 | −0.036 |
| 500 | 5.38 | 19.9 | 20.3 | PASS | 0.81 | 3.77 / 4.35 / 5.03 | 0.20 | −0.051 |
| 700 | 5.54 | 19.5 | 20.2 | PASS | 0.86 | 3.69 / 4.32 / 5.12 | **0.18** | −0.034 |
| 800 | 5.44 | 19.7 | 20.5 | PASS | 0.82 | 3.65 / 4.26 / 5.03 | 0.24 | −0.029 |
| 1000 | 5.55 | 19.4 | 20.0 | PASS | 0.86 | 3.79 / 4.40 / 5.21 | 0.28 | −0.030 |
| 1200 | 5.67 | 19.0 | 19.9 | PASS | 0.86 | 3.73 / 4.40 / 5.34 | 0.33 | −0.060 |
| 1300 | 5.67 | 18.9 | **19.6** | PASS | 0.86 | 3.79 / 4.49 / 5.44 | 0.38 | −0.041 |
| **1400** | 5.66 | 19.0 | **19.6** | PASS | **0.87** | 3.58 / 4.37 / 5.35 | 0.32 | −0.062 |

Every checkpoint passes 23/23 and 8/8 Monte-Carlo worlds.

### 20.2 100 m courses (5.5 m/s command, seed 0)

| ckpt | Flat: time / steady / top | Uneven: time / avg / roll / drift max | Blocks: result / time / roll / pitch / off-line / % driven around |
|---|---|---|---|
| S700 | **19.3 / 5.64 / 5.79** | 26.6 / 4.13 / 21° / 0.96 m | finished 34.0 / 53° / 32° / 6.9 m / 37 % |
| 100 | 20.2 / 5.36 / 5.45 | 27.0 / 4.06 / 16° / 1.73 | fell after 3 s |
| 300 | 20.9 / 5.17 / 5.26 | 27.0 / 4.07 / 20° / 0.88 | fell |
| 400 | 20.7 / 5.22 / 5.32 | 26.9 / 4.08 / 26° / 0.84 | finished, 20 m off line, 52 % around |
| 500 | 20.5 / 5.27 / 5.37 | 27.3 / 4.01 / 19° / 0.89 | finished 35.1 / 27° / 42° / 4.9 m / 12 % |
| 600 | 20.7 / 5.21 / 5.26 | 25.3 / 4.35 / 18° / 0.90 | stuck |
| 700 | 20.1 / 5.37 / 5.54 | 25.3 / 4.36 / 22° / 1.11 | finished 42.3 / 35° / 41° / 9.3 m / 28 % |
| 800 | 20.3 / 5.34 / 5.45 | 25.9 / 4.26 / 26° / 0.97 | **finished 38.2 / 37° / 25° / 1.5 m / 0 %** |
| 900 | 20.3 / 5.33 / 5.40 | 26.3 / 4.16 / 18° / 0.85 | finished 37.5 / 46° / 44° / 5.1 m / 23 % |
| 1000 | 20.0 / 5.40 / 5.55 | 25.3 / 4.35 / 18° / 0.87 | fell |
| 1100 | 20.2 / 5.35 / 5.49 | 27.8 / 3.94 / 20° / 1.78 | fell |
| 1200 | 19.5 / 5.55 / 5.67 | **25.1 / 4.39 / 18° / 0.44** | fell |
| 1300 | **19.4 / 5.58** / 5.66 | 26.5 / 4.13 / 26° / 1.02 | fell |
| **1400** | 19.6 / 5.54 / 5.65 | 25.8 / 4.25 / 18° / 1.28 | finished 38.1 / 40° / 41° / 2.3 m / 0 % |

### 20.3 `model_1400` in the viewer, 5.5 vs 4.0 m/s (seed 0)

Output: `analysis/course100/s2_1400_view_{flat,uneven,blocks}/` (the 4.0 m/s run overwrote the 5.5 one).

| Course | 5.5 m/s command | 4.0 m/s command |
|---|---|---|
| Flat 104 m | 19.6 s; steady 5.54, top 5.65; roll 2°, pitch 6° | 24.5 s; steady 4.36, top 4.39; roll 2°, pitch 3° |
| 10 cm uneven 108 m | 25.8 s; avg 4.25, top 4.66; roll 18°, pitch 14° | 28.1 s; avg 3.90, top 4.22; roll 18°, pitch 14° |
| 10 cm blocks 108 m | finished 38.1 s; avg 2.81; roll 40°, pitch 41° | **fell 15 m into the blocks (6 s), pitch 56°, nose-down** |

### 20.4 What worked

1. **Removing CaT ended the stall band.** All 14 checkpoints pass the stall guard, against 4–10 failures at gait_sprint 1200–2400. Together with §18 and §19 this confirms CaT (even calf / hip / tilt at p_max 0.02) as the cause.
2. **A 25 % step-start lane** (60 % at 2–3.5 m/s, 40 % at 3.5–6 m/s) keeps launches from standstill working across the whole run.
3. **Yaw at speed went from 0.71 to 0.86–0.87,** the best of any policy so far. Likely causes: lower exploration noise (std cap 0.35, entropy 0.001) and the lateral-slip penalty.
4. **Overshoot is smaller in the middle range:** 3.5 → 3.58–3.79 and 4.0 → 4.26–4.49 (S700: 4.03 / 4.59), from the 1.0× progress cap and the `overspeed` penalty.
5. **Payload is better:** 100 m with 10 kg in 19.6 s at 1300 and 1400 (S700: 20.1 s). The motor-strength randomization probably helped.
6. **Uneven ground is better:** 25.1–25.8 s on 10 cm bumps (S700: 26.6 s). Checkpoint 1200 drifts only 0.44 m.
7. **Flat ground is stable at both speeds:** 2° roll and 3–6° pitch at 4.0 and 5.5 m/s.
8. **Block crossing changed from dodging to crossing:** 0–28 % driven around (S700: 37 %), the effect of the block dashes.

### 20.5 What failed or is still weak

1. **10 cm blocks are not reliable.** 6 of 14 checkpoints fell at 5.5 m/s, and `model_1400` fell at 4.0 m/s while finishing at 5.5. The falls are nose-down (pitch 41–59°): a front wheel hits a 10 cm face (higher than the 8.6 cm wheel radius) without lifting. Slower is not safer: at 4 m/s the gait has more ground contact and less flight.
2. **Peak speed dropped by 0.1–0.15 m/s.** Top 5.66–5.67 (S700: 5.79), flat steady 5.54–5.58 (5.64). This is the expected cost of the overshoot fix and the randomization; it is still above 5.5.
3. **Overshoot remains at 5 m/s** (5.3–5.4, +7–9 %) and is +9 % at 4.0 on the flat course.
4. **The calf margin is back at −0.03 to −0.06 rad** without CaT. The −30 penalty alone does not hold it.
5. **Leg saturation rose again,** from 0.18 at 700 to 0.32–0.38 at 1200–1400.
6. **The single-seed block course is noisy:** neighbouring checkpoints flip between finishing and falling. Judge blocks over several seeds and speeds.

### 20.6 Decision and next

**`gait_sprint2/model_1400` is the all-round candidate:**
- 5.66 m/s, 19.0 s, 23/23, stall guard PASS;
- best yaw (0.87) and payload (19.6 s);
- stable on flat ground and bumps.

**Alternatives:**
- `model_800` for the safest single block run;
- S700 for pure speed.

Set `deploy.yaml` `lin_vel_x` to `[-1.0, 5.5]` before submitting.

**Next:**
1. Run the block course at seeds 0–2 and 2.0 / 3.0 / 4.0 / 5.5 m/s for 1400, 800 and S700; pick by falls.
2. If all of them fall, fine-tune from 1400 for blocks only:
   - wider block-dash range (2.5–5.5 m/s) and a larger share;
   - front-leg swing clearance on the obstacle column;
   - a penalty on fast nose-down pitch.

   Keep everything else unchanged.


## 21. Model soups of gait_sprint and gait_sprint2 checkpoints: ❌ no gain (9 Nov)

**Method:** `scripts/model_soup.py` takes a uniform average of `_jit.pt` weights. There is no retraining. Three soups were built:

- **A:** `gait_sprint` 600 + 700 + 800;
- **B:** `gait_sprint2` 1200 + 1300 + 1400;
- **C:** S700 + S2-1400.

Each soup ran through the leaderboard proxy (`--vmax 5.5 --mc 8`), the stall guard, and the flat and 10 cm blocks 100 m courses (seed 0).

| | S700 | S2-1400 | Soup A | Soup B | Soup C |
|---|---|---|---|---|---|
| Proxy top / 100 m | 5.79 / 18.7 s | 5.66 / 19.0 s | 5.82 / 18.82 s | 5.65 / 18.98 s | 5.72 / 18.8 s |
| Flat steady / top | 5.64 / 5.79 | 5.54 / 5.65 | 5.62 / 5.83 | 5.54 / 5.64 | 5.61 / 5.71 |
| Sim score | 80.3 | 81.4 | 82.3 | 83.7 | 81.5 |
| Joint margin | −0.007 | −0.062 | +0.019 | −0.057 | −0.021 |
| Leg sat | 0.39 | 0.32 | 0.32 | 0.35 | 0.44 |
| Yaw | 0.71 | 0.87 | 0.72 | 0.87 | 0.78 |
| Sweep 3.5 / 4 / 5 | 4.03 / 4.59 / 5.39 | 3.58 / 4.37 / 5.35 | 3.94 / 4.56 / 5.29 | 3.70 / 4.41 / 5.40 | 3.91 / 4.57 / 5.54 |
| t90 | 3.42 s | 2.90 s | 3.86 s | 2.66 s | 2.90 s |
| 10 kg 100 m | 20.1 s | 19.6 s | 20.3 s | 19.7 s | 19.7 s |
| Blocks | finished, 37% around | finished | fell at 7.8 m, pitch 53° | finished 27.8 s, roll 29°, 52% around, lateral 6.9 m | stuck at 49.8 m, roll 34°, pitch 50° |

All soups pass the gate (23/23) and the stall guard.

**What worked:**

- Soup A smooths the calf overshoot: it is the first positive joint margin, and its hardware score is 0.32 vs 0.17.
- Soup A also has the best flat top speed (5.83).
- Soup B keeps 1400's control (t90 2.66 s, lateral 0.05 m, yaw 0.87) and has the highest sim score.

**What failed:**

- No soup improves the 100 m time over S700.
- On blocks, A fell, C got stuck, and B mostly avoided the blocks.
- Soup A launches more slowly (t90 3.86 s) and drifts more (0.73 m).

**Why:** the checkpoints are not in one basin. They are 100 iterations apart at lr 1e-4, or across a warm start (C), and the max per-weight deviation from the soup is 0.23–1.31. Weight averaging works when the checkpoints come from one long, slow late phase, as in Soumil's soup (6.07 top / 5.48 avg).

**Decision:**

- S700 remains the submission candidate.
- Soups are only worth retrying from a dedicated low-lr polish run: warm start from S700 at lr ≈ 3e-5, about 500 iterations, saves every 50, combined greedily (keep a checkpoint only if the proxy and blocks improve).
- Speed gains beyond 5.8 m/s should come from the launch (t90 3.4 s → about 2.7 s, worth about 0.5 s on 100 m), not from soups.
- Blocks results here are single seed; confirm on seeds 1–3 before any final choice.

---

## 22. TODO after reading Soumil's `tg-teacher-wip` (9 Nov, up to `3c7e442`)

Source: his `CHANGES.md` (Sprint2, Course Runs 1–2, Turn Run 3, Robust Run 4, checkpoint soups) and `docs/superpowers/specs/2026-11-09-run4-robust-design.md`.

### 22.1 What his branch shows that we have not tested

- **The xTerra course and suite are harder than our three 100 m courses:**
  - a 1.4 m corridor with a 90° turn, where the operator holds the test speed and caps yaw at 1 rad/s;
  - the suite's stairs are **64 risers** of 10 cm (training hills had ≤ 4);
  - the course hurdles are **12 cm × 5 cm bars** (taller than the 8.6 cm wheel radius).
- **His best checkpoint, soup 13500 + 14799 + 17000:** 100 m in 18.25 s (5.48 m/s average), top 6.07 m/s, suite 20/22. It falls at the corridor turn at commands 3 and 5. This was measured on his harness (5-heading dash), not our proxy.
- **Std freeze bug in rsl_rl:** the distribution is built from `std.clamp(std_range)`, so any std entry above the cap gets zero gradient. Our Sprint2 lowered the cap 0.5 → 0.35 while warm-starting from S700 (std at 0.5), so those dims were pinned at 0.35 for the whole run. His fix: `xterra_loco/mjlab/rl/std_unfreeze.py`.
- **Gait vs cruise speed:** fast checkpoints trot at ~0° pitch with the front wheels airborne ~50 % of the time; slow ones run 15–17° nose-down and drag the front wheels.
- **Soups work for him:** his parents are from one `--resume` lineage, 1000+ iterations apart, with different strengths (13500 cruise, 14799 start). Ours failed (§21).

### 22.2 TODO

**Port from his branch:**

- [ ] Port `std_unfreeze.py` (and its hook in `XTerraOnPolicyRunner.load`) into `rith-run` before the next warm start. Recheck the Sprint2 std per dimension in TensorBoard.
- [ ] Port his dash-lane metric (`Metrics/twist/dash_v_sum / dash_cnt`: mean forward speed over the first 18 s from standing, command U(5, 6)) to pick checkpoints during training.
- [ ] Port his `deploy.yaml` writer change (A2: `lin_vel_x` = trained envelope) so it stops needing a manual fix before submitting.

**Evaluate on a common harness:**

- [ ] Run S700, S2-1400 and his soup (`runs/soups/s13500_14799_17000.pt`, ask Soumil if it is not committed) through **our proxy** (`--vmax 5.5 --mc 8`, stall guard) **and his battery** (`analysis/soups/battery.sh`: 5-heading dash, course at commands 1/2/3/5, corridor alone 1.5–3.0, 18 stairs probes, suite).
- [ ] Run the **full default course** (corridor, 64-riser stairs, 12 cm bars) on S700 and S2-1400. So far only the flat, uneven and blocks sections were run.
- [ ] Run his gait diagnostic on S700 and 1400: pitch, front-wheel airborne fraction and FL–RR correlation over the 50–100 m cruise.
- [ ] Pick the team submission from the combined results; keep the loser as fallback.

**For our next run (one change group at a time, lesson from §18):**

- [ ] Target speed capping (his Course / Turn idea): the observed command is unchanged but rewards pay against a capped target on stairs / obstacles and at `1.0 / |wz_cmd|` in turns. Candidate fix for our block falls and overshoot.
- [ ] Add 12-riser stairs and a bars column if the full course shows we fail them.
- [ ] Check `wheel_brake` weight against `sprint_speed` with a reward audit (his: −1e-3 made front-wheel dragging nearly free; Run 4 uses −3e-3).

**Suggest to Soumil:**

- [ ] His Run 4 has no hardware terms: add our motor strength ×U(0.9, 1.1), ground rolling 0.005–0.015 m / contact softness, and check the calf joint margin and leg torque saturation before his checkpoint becomes the submission.
- [ ] Flag the risk in Run 4: ~6 changes at once and 47.5 % of envs on hard terrain (Run 3 already lost dash speed in 29 of 31 checkpoints).

---

## 23. `highspeed_stride3_gait_sprint3` (Run 1): results (9–10 Nov)

Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint3-Dhav1w-Phase3` (CHANGES.md §13), warm-started from gait_sprint2 `model_1400`, run `2026-11-09_23-38-15` on the cluster, checkpoints 100–1900 (800 missing). Evaluated on the cluster with `HOST=local ... SPEED=6.0 scripts/watch_eval_checkpoints.sh`: proxy (`--vmax 6.0 --mc 8`) + stall guard, 100 m flat / 10 cm uneven / 10 cm blocks / grass-like at a 6.0 command, seed 0. Summary: `analysis/progress_gait_sprint3.txt`.

### 23.1 Every checkpoint

23/23, 8/8 MC worlds, stall guard PASS and 0 self-contacts at every checkpoint.

| ckpt | Top / 100 m | 10 kg 100 m | Flat 104 m / steady | Uneven 108 m | Blocks 108 m | Grass 108 m | CoT | Leg sat | dash hf | Yaw |
|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 5.90 / 18.22 | 19.08 | 18.8 / 5.78 | **fell** | fin 38.2 | 22.0 | 0.64 | 0.41 | 0.25 | 0.84 |
| 900 | 5.94 / 18.34 | 19.30 | 18.9 / 5.75 | 25.3 | fin 40.5 | 23.1 | 0.67 | 0.34 | 0.23 | 0.89 |
| **1100** | **5.99 / 18.22** | 19.10 | **18.7 / 5.81** | 25.1 | fin 39.1 | 22.8 | 0.66 | 0.33 | 0.20 | **0.90** |
| 1200 | 5.88 / 18.38 | 19.34 | 18.9 / 5.75 | **24.5** | fin 36.4 | 22.8 | 0.67 | 0.32 | 0.16 | 0.90 |
| **1500** | **6.00** / 18.48 | 19.46 | 18.7 / 5.79 | 25.7 | fin 39.3 | 23.0 | 0.69 | **0.26** | **0.12** | 0.89 |
| 1900 | 5.92 / 18.44 | 19.24 | 18.9 / 5.75 | 26.4 | **fell** | 22.4 | 0.68 | 0.36 | 0.30 | 0.83 |

Blocks: 8 of 18 checkpoints fell or got stuck. Calf margin −0.04 to −0.07 rad everywhere.

### 23.2 CoT vs speed

| Speed (m/s) | 1.1 | 2.2 | 3.0 | 3.6 | 4.3 | 4.9 | 5.3 | dash ~5.8 |
|---|---|---|---|---|---|---|---|---|
| S2-1400 | 0.27 | 0.38 | 0.47 | 0.47 | 0.54 | 0.59 | 0.62 | 0.65 |
| sprint3 1500 | 0.27 | 0.38 | 0.47 | 0.48 | 0.56 | 0.62 | 0.65 | 0.69 |

- Identical below 3.5 m/s (wheel friction / damping / rolling: physics).
- Above 4 m/s, 1500 is 0.02–0.03 worse at the same speed, and runs faster.
- CoT rose with the iteration (correlation 0.8): the `energy_eff_run` change (weight 1.5, scale 0.5) did not work.
- Top − average over 100 m is 0.5–0.6 m/s (the launch); cruise ≈ top − 0.15–0.2; the 100 m time follows the average (1100 beats 1500 on 100 m with a lower top).

### 23.3 Viewer runs on the PC (`sim2sim` with the live speed log)

- 1500, flat, 6.0 command, 22 s: 121.6 m, 0.38 m sideways, mean 5.53 incl. the launch (cruise ≈ 6.0).
- 1100, flat, 6.5 command, 22 s: 5 m/s at 2.5 s, 5.5 at 4 s, 5.9 at 8 s, then **exactly 6.00 m/s from 10 s to 22 s**; 100 m at ~18.0 s; 1.3 m sideways; body height 0.50–0.52 m. A 6.5 command does not go above 6.0.
- 1500 on the courses (6.0 command): grass-like 23.0 s (4.88 m/s on the grass, roll 11°), 10 cm uneven 25.4–25.7 s (roll 16–19°), 10 cm blocks finished but **52° roll / 44° pitch** on the PC and 34° / 29° on the cluster: same model, same seed, different outcome (MuJoCo build differences grow on blocks). Judge blocks over several seeds.

### 23.4 Verdict

Fastest and stable at the time (1100 for the 100 m, 1500 for motor load), but no CoT gain, more jitter, slower launch, blocks unreliable, calf margin negative. The 6.0 plateau is explained in §24.

---

## 24. Why gait_sprint3 stops at exactly 6.0 m/s: diagnostics on `model_1500` (10 Nov)

100 m dash at a 6.5 command, cloud CPU, leaderboard harness: `scripts/stride_diag_dhav1w.py --vmax 6.5 --only dash` plus a per-joint energy hook on the actuator clip.

| Quantity | Value | Meaning |
|---|---|---|
| Cruise / top 1 s | 5.83 (p05–p95 5.69–5.93) / 6.00 m/s | plateau |
| **`sprint_speed`** | `clamp(v − 3.0, 0, v_ceiling − 3.0)`, **`v_ceiling` 6.0** | **pays nothing above 6.0 m/s** |
| Stride frequency | 5.1 Hz per wheel | cadence regime (literature: 3–4 Hz, speed from stride length) |
| Duty / wheels down | 0.16–0.19; 0 wheels 44 %, 1 wheel 42 %, 2 wheels 14 % | stance ~35 ms, under 2 policy steps |
| Stance rim speed | 2.84 (rear) – 3.01 (front) m/s | pinned: at ~240 N, 14(1 − ω/45) = 0.2 + 0.0339ω + 0.01·240 → ω ≈ 33 rad/s |
| Stance stroke | 2.34–2.49 m/s | the legs' contribution |
| Stance skid | +0.48–0.50 m/s (+0.6–0.9 at touchdown) | the grounded wheels brake |
| Swing lift p50 | 3.2–3.9 cm | gait gate FAIL (≥ 5 cm) |
| Calf / thigh speed p95 | 85 % / 31 % of no-load | the calf binds, the thigh has headroom |
| Launch | 5 m/s at 2.4 s (7.3 m) | |
| Energy (cruise, abs) | wheels 316 W (36 %, CoT 0.24), calf 293 W (255 positive), **thigh 257 W (197 W negative)**, hips 8 W; CoT 0.667 | the thigh is braking (driven back by the skidding wheels), not retracting |
| Joint-limit margin | **rear calves past their upper (extension) stop −0.86 rad 12 % of dash steps, 6.5 cm deep**; front calves 0.3–0.5 %, 2 cm | the proxy's −0.06 margin is the rear calves in push-off |

v_body ≈ rim (2.9) + stroke (2.4) + skid (0.5). 7 m/s without skid needs a ≈ 4.2 m/s stroke: thigh ≈ 11.6 rad/s (61 % of no-load, ≈ 15.6 N·m left vs ≈ 10 N·m needed against rolling resistance), feasible on paper; the calf and the 35 ms stance bind. This motivated gait_sprint4 (CHANGES.md §14; plan: project doc `claude/sprint4-plan.md`).

---

## 25. `highspeed_stride3_gait_sprint4`: results (10 Nov)

Task `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint4-Dhav1w-Phase3` (CHANGES.md §14), warm-started from gait_sprint3 `model_1500`; phase A (speed: ceiling 7.5, stroke cap 4.5, `wheel_brake` −1e-2, stride-period penalty) from iteration 0, phase B (adaptive calf / saturation weights, leg smoothness, wider DR) ramped in over 800–1200. Checkpoints 100–1800, proxy `--vmax 7.0 --mc 8`, courses at a 7.0 command, seed 0. Summary: `analysis/progress_gait_sprint4.txt`.

### 25.1 Every checkpoint

8/8 MC worlds, stall guard PASS, 0 self-contacts everywhere; 23/23 except **700 and 1000** (22/23, `payload_com_x+0.07`).

| ckpt | Top / 100 m | Flat steady | 10 kg 100 m | Grass | Uneven | Blocks | CoT | t90 | Leg sat | hf dash/max | Yaw | Calf margin |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S3-1500 (cmd 6) | 6.00 / 18.48 | 5.79 | 19.46 | 23.0 | 25.7 | fin | 0.69 | 3.5 | 0.26 | 0.12/0.16 | 0.89 | −0.06 |
| 100 | 5.43 / 19.52 | 5.37 | 19.62 | 24.7 | 34.4 | fin 31.5 | 0.66 | 2.1 | 0.30 | 0.23/0.26 | 0.86 | −0.07 |
| 200 | 6.23 / 17.48 | 6.06 | 19.08 | 22.0 | 24.8 | fell | 0.68 | 3.3 | 0.40 | 0.11/0.17 | 0.83 | −0.07 |
| **300** | **6.50 / 17.10** | **6.22** | 19.02 | **21.2** | 24.9 | fin 28.7 (17.9 m off line) | 0.70 | 4.1 | 0.36 | 0.10/0.13 | 0.86 | −0.07 |
| 400 | 6.45 / 17.34 | 6.11 | 19.18 | 21.1 | 25.4 | fin 32.3 | 0.69 | 5.2 | 0.40 | 0.11/0.14 | 0.82 | −0.07 |
| 500 | 5.78 / 18.52 | 5.59 | 19.28 | 21.3 | 24.7 | fin 35.3 | 0.69 | 2.5 | 0.33 | 0.21/0.21 | 0.80 | −0.07 |
| 600 | 6.38 / 17.40 | 6.12 | 19.10 | 21.8 | 25.3 | fin 27.9 | 0.70 | 4.4 | 0.40 | 0.12/0.14 | 0.83 | −0.07 |
| 700 | 6.32 / 17.42 | 6.10 | 19.16 | 21.4 | 25.9 | fell | 0.70 | 3.7 | 0.40 | 0.11/0.13 | 0.83 | −0.07 |
| 800 | 6.30 / 17.82 | 6.05 | 19.02 | 22.0 | 25.3 | fell | 0.70 | 4.5 | 0.37 | 0.11/0.13 | 0.82 | −0.07 |
| 1000 | 5.97 / 18.32 | 5.78 | 19.30 | 21.9 | 25.2 | fell | 0.71 | 3.7 | 0.23 | 0.13/0.14 | 0.79 | −0.07 |
| 1300 | 6.37 / 18.44 | 5.83 | 19.62 | 22.3 | 25.2 | fin 31.9 | 0.68 | **8.8** | 0.23 | 0.09/0.11 | 0.76 | −0.07 |
| 1400 | 5.51 / 19.88 | 5.32 | 20.22 | 23.4 | 25.4 | fin 33.0 | 0.66 | 3.7 | **0.17** | **0.07/0.08** | 0.72 | −0.07 |
| 1500 | 5.45 / 19.90 | 5.29 | 20.14 | 23.9 | **fell** | fell | 0.66 | 3.6 | 0.21 | 0.08/0.08 | 0.71 | −0.08 |
| 1800 | 5.60 / 19.40 | 5.44 | 19.80 | – | 25.1 | fin 29.7 | 0.64 | 3.5 | 0.20 | 0.08/0.09 | 0.74 | −0.07 |

Below a 5 m/s command the sweeps are unchanged (5.0 → 5.22–5.30 for 300 / 400 / 600, 5.24 for S3-1500): the gain is entirely above 6 m/s.

### 25.2 `model_300` in the viewer on the PC (`--cam-view 2.5 -20 150`, 7.0 command)

| Course | Result | Time | Section avg | Top 1 s | Max roll / pitch |
|---|---|---|---|---|---|
| Flat 104 m | finished | 17.6 s | 6.22 | 6.49 | 4° / 5° |
| Grass-like 108 m | finished | 21.5 s | 5.25 | 5.52 | 9° / 7° |
| 10 cm uneven 108 m | finished | 24.8 s | 4.46 | 4.76 | 18° / **22°** |
| 10 cm blocks | **stuck at 6.3 m** | – | – | 5.62 (run-up) | 18° / **59°** (nose wedged on the first block) |

Flat, grass and uneven reproduce the cluster within 0.3 s. Launch pitch 12° (S3-1500: 10°).

### 25.3 What worked, what failed

- **Phase A worked:** +0.5 m/s top (6.00 → 6.50), −1.4 s over 100 m (18.5 → 17.1), flat cruise 5.8 → 6.2, grass-like 23.0 → 21.2 s, all stable. Lifting `sprint_speed`'s 6.0 ceiling was the main lever.
- **Phase B over-corrected:** leg saturation 0.36 → 0.17–0.21 and jitter 0.10 → 0.07–0.09 (targets met), but −0.8 m/s (top 5.45–5.7, 100 m 19.4–19.9 s), yaw at speed 0.86 → 0.71–0.76, and the **calf margin did not move**: it is the rear calves' push-off into the extension stop, which no penalty removed.
- **Still weak:** launch (t90 3.3–5.2 s, 8.8 s at 1300), 10 cm blocks (6/18 fell; nose-down wedging at full speed), CoT ~0.70.

### 25.4 Decision and next

- **Submission candidate: `model_300`** (400 / 600 alternatives). Proxy 6.50 m/s ≈ 6.3 on the board (leader 6.21). Check blocks over seeds 0–2 at 5.0 and 7.0 before the final pick.
- Next run (warm start from 300): keep phase A; lighter phase B (smoothness at ~1/3, looser saturation target, no grass widening yet); rear-calf fix by a **training-only stricter calf limit** (§26); obstacle-terrain speed target + front-leg clearance for blocks; optionally a longer actor history (§26).

---

## 26. Judge's clarifications (xTerra, 10 Nov)

Also recorded in `CLAUDE.md` §1 and the project doc `claude/judge-rules.md`.

| # | Item | Clarification |
|---|---|---|
| 1 | Action scales | Not recommended unless the hardware effect is understood |
| 2 | Joint limits, torques, velocities | Fixed on the robot, no point changing them in `deploy.yaml`; **in training anything goes** |
| 3 | Default joint positions | May change |
| 4 | Kp / Kd | May change; kp 40 / kd 1.0 is the only hardware-tested set; watch for oscillation or slow motion; **wheel kd ≤ 1.5** |
| 5 | Observations | Don't change |
| 6 | Policy rate | 50 Hz |
| 7 | History length | Our choice |
| 8 | Nominal height | Follows the default joint positions |

What it opens up for us:

- **Calf margin:** train with the rear-calf upper limit moved inward (e.g. −0.86 → −0.94 rad) in the training model only; the push-off then stops short of the real stop. Cheapest fix for the −0.07 margin.
- **History 6 → 10–16 frames** (`scripts/mjlab/extend_history.py`, zero-initialised older frames: exact warm start): contact / terrain inference for blocks and grass.
- **Default pose:** an exact warm start is possible by shifting the actor's and estimator's input biases and the output bias by the pose change; trade-off between push-off range and block clearance.
- **Wheel kd** does not raise top speed: the policy commands 45 rad/s and kd·(45 − ω) > 14(1 − ω/45) for any kd ≥ 0.31, so the DC curve limits the wheel torque. Only low-speed tracking and braking change.
- **Leg Kd:** damping dissipates roughly kd·q̇² (≈ 0.1 of CoT estimated at kd 1.0); lowering it may save energy but is untested on hardware.

---

## 27. `highspeed_stride3_gait_sprint5`: results (11 Nov)

Run `highspeed_stride3_gait_sprint5/phase3/2026-11-11_11-08-49` (warm start gait_sprint4 `model_300`, `--max_delay 6`, 2000 iterations). Plan: project doc `claude/sprint5-plan.md`; what changed: CHANGES §17. Every 100th checkpoint through eval v3 (`--vmax 7.0`, 103 rollouts each), stall guard, gait gate and the four 100 m courses (`analysis/progress_gait_sprint5.txt`, `analysis/leaderboard/gait_sprint5__model_*_jit/`).

### 27.1 All checkpoints

| it | top m/s | 100 m s | gate | tracks to | rear calf past | wheel self-contact rollouts | latency40 self samples | stand rad | yaw 6.3 | falls |
|---|---|---|---|---|---|---|---|---|---|---|
| 100 | 5.99 | 17.90 | 54/54 | 3.5 | 21 % | 7 | 4192 | 0.169 | 0.23 | 0 |
| 200 | 5.95 | 18.02 | 53/54 | 1.5 | 28 % | 10 | 4601 | 0.129 | 0.24 | 0 |
| 300 | 6.01 | 17.90 | 52/54 | 1.5 | 34 % | 17 | 3832 | 0.106 | 0.17 | 1 |
| 400 | 6.20 | 17.62 | 52/54 | 1.5 | 32 % | 13 | 5797 | 0.081 | 0.28 | 1 |
| 500 | 6.18 | 17.66 | 51/54 | 3.0 | 32 % | 15 | 4997 | 0.081 | 0.26 | 1 |
| 600 | 6.15 | 17.74 | 47/54 | 3.5 | 32 % | 24 | 4253 | 0.076 | 0.23 | 1 |
| 700 | 6.21 | 17.56 | 37/54 | 1.5 | 27 % | 40 | 5441 | 0.072 | 0.23 | 1 |
| 800 | 6.16 | 17.68 | 52/54 | 3.5 | 30 % | 14 | 4402 | 0.086 | 0.19 | 0 |
| 900 | 6.13 | 17.86 | 47/54 | 4.0 | 26 % | 20 | 3415 | 0.097 | 0.23 | 0 |
| 1000 | 6.20 | 17.74 | 40/54 | 1.5 | 35 % | 29 | 2355 | 0.092 | 0.21 | 0 |
| 1100 | 6.30 | 17.54 | 46/54 | 7.0 | 35 % | 21 | 1165 | 0.085 | 0.22 | 0 |
| **1200** | 6.23 | 17.74 | **54/54** | 6.5 | 31 % | 12 | 2782 | 0.081 | 0.18 | 0 |
| 1300 | 6.30 | 17.56 | 51/54 | 6.5 | 30 % | 14 | 1035 | 0.080 | 0.19 | 0 |
| 1400 | 6.26 | 17.68 | 46/54 | 7.0 | 36 % | 19 | 489 | 0.087 | 0.22 | 0 |
| 1500 | 6.25 | 17.66 | 47/54 | 6.5 | 41 % | 17 | 794 | 0.084 | 0.19 | 0 |
| 1600 | 6.27 | 17.58 | 43/54 | 6.5 | 53 % | 27 | 769 | 0.078 | 0.20 | 1 |
| 1700 | 6.42 | 17.32 | 46/54 | 7.0 | 44 % | 24 | 7349 | 0.079 | 0.13 | 0 |
| 1800 | 6.53 | 16.94 | 52/54 | 7.0 | 34 % | 16 | 2094 | 0.089 | 0.26 | 1 |
| **1900** | **6.68** | **16.54** | 52/54 | 7.0 | 31 % | 12 | 4658 | 0.094 | 0.21 | 0 |

Rear calf past = worst share of the 4-7 m/s ladder rungs with a rear calf past the real -0.86 stop (min margin -0.071 to -0.077 rad at every checkpoint). Gate failures are all self-contacts (same-side wheels, FL-RL / FR-RR), except the 10 kg front-COM launch (nose down, trunk contact) in 300-700. Falls outside the gate: `stress_latency40` (40 ms latency) in 1600 / 1800. No checkpoint has a ladder rung at 4-7 m/s that passes clean. `model_1900` courses: flat 100 m 17.2 s, 10 cm uneven 26.2 s, 10 cm blocks 27.3 s, grass 21.5 s, worst tilt 24.6 deg, no near-falls.

### 27.2 `model_1200` vs gait_sprint4 `model_300`

| | S4 `model_300` | S5 `model_1200` |
|---|---|---|
| Top / 100 m | **6.49 / 17.14 s** | 6.23 / 17.74 s |
| 100 m 10 kg centre / rear-left COM | 19.02 / **19.38** | 19.04 / 20.60 |
| 100 m field / s2r | 18.72 / 18.22 | **18.44 / 18.12** |
| Time to 90 % of top | 4.32 s | **3.94 s** |
| Stop from top speed | 4.53 m, 6.8 deg | 4.41 m, 5.8 deg |
| Gate / MC / series | 54/54, 16/16, 12/12 | 54/54, 16/16, 12/12 |
| Series with self-contact / latency40 samples | 9/12 / 5146 | 8/12 / **2782** |
| Dash wheel gap | **7.3 cm** | 1.9 cm |
| Rear calf past stop (dash) | -0.076 rad, 22 % | -0.073 rad, 27 % |
| Leg saturation (dash) | **0.36** | 0.53 |
| Stand posture | 0.19 rad | **0.08 rad** |
| Tracks to / clean to | **7.0 / 3.0** | 6.5 / 2.5 |
| Field ladder reaches | 5.97 | **6.20** |
| Yaw 6.3 m/s / 1 rad/s at 4.2 m/s | **0.22-0.23 / 0.44** | 0.18-0.21 / 0.39-0.41 |
| CoT (dash) | 0.70 | 0.71 |
| Sim score (ours) | **72.1** | 69.3 |

Gait by speed (gait, roll std, bounce share):

| m/s | S4 `model_300` | S5 `model_1200` |
|---|---|---|
| 4.0 | trot, 0.58 deg, 0.21 | trot, 1.04 deg, 0.34 |
| 4.5 | trot, 0.77, 0.43 | trot, 1.12, **0** |
| 5.0 | trot, 0.86, 0.45 | trot, 1.56, **0** |
| 5.5 | gallop, 1.54, 0.34 | **trot**, 2.00, 0 |
| 6.0-7.0 | gallop, 2.0-2.2, ~0 | gallop, 2.1-2.5, 0 |

### 27.3 Analysis

- **Worked:** `stand_pose` + the stop lane (posture 0.19 -> 0.08 rad from `model_400`); speed with the lighter phase B (late checkpoints beat sprint4: 6.68 m/s, 16.54 s); bounce at 4.5-5.5 m/s gone and the trot held to 5.5 m/s in the middle checkpoints.
- **Failed, training-only calf stop (S3):** the policy rests the calf on the -0.94 training stop instead of commanding less extension. With the real -0.86 stop the calves extend further than ever in training (past-stop time up from 22 % to 27-53 %, depth unchanged), the legs get longer and the same-side wheels close in: dash gap 7.3 -> 1.9-3.0 cm, self-contacts now without any latency. `wheel_clearance` measured the training geometry, where the gap was larger, so it never saw them. Judge clarification #2 is safe only together with a penalty on the commanded target / angle.
- **No effect:** yaw at speed (`lat_acc_max` 3.5, `track_yaw_run` +1.0, `turn_outward_lean`): 0.13-0.28 at 6.3 m/s, as before. Roll std went up, not down.

### 27.4 Decision and next

- **Submission stays gait_sprint4 `model_300`**: same gate, 0.6 s faster, 7.3 cm wheel gap. `model_1200` is the alternative if posture weighs more than 0.6 s; `model_1900` (fastest) fails the gate on self-contact.
- **Sprint6:** warm start `model_1900`; real calf stop back in training, plus penalties on the calf target and angle beyond -0.90 rad; `wheel_clearance` -100 or CaT on wheel distance < 2r + 3 cm; yaw-at-speed weight x3 and more turning dashes; keep `stand_pose`, the stop lane and the speed settings.


## 28. `highspeed_stride3_gait_sprint6`: results and the 100 m sprint test (11–12 Nov)

Run `highspeed_stride3_gait_sprint6/phase3/2026-11-11_23-00-56` (variant A only: warm start sprint5 `model_1900`, `--max_delay 6`, 2000 iterations). Plan and implementation: CHANGES §18, project docs `claude/sprint6-plan.md`, `sprint6-implemented.md`, `sprint6-results.md`, `sprint-eval-3models.md`.

### 28.1 Eval v3 (`--vmax 7.0`, every 100th checkpoint)

Results: `analysis/leaderboard/2026-11-11_23-00-56__model_*_jit/`, `analysis/stride_diag/gait_sprint6_*`, summary `logs/console/sprint6_eval_summary.txt`.

| it | top / 100 m | gate | latency40 self samples | worst calf margin 4-7 | past-stop share | roll sd 6 / 7 m/s | diag corr 5 / 7 | leg sat 7 m/s |
|---|---|---|---|---|---|---|---|---|
| S5 1900 | 6.68 / 16.5 | 52 | 4658 | -0.068 | 0.345 | 1.96 / 2.03 | 0.41 / 0.15 | 0.56 |
| 100 | 6.46 / 16.9 | 54 | 1180 | -0.054 | 0.013 | 2.27 / 2.35 | 0.24 / 0.12 | 0.61 |
| 500 | 6.51 / 17.1 | 54 | 832 | -0.049 | 0.033 | 1.78 / 1.79 | 0.29 / 0.20 | 0.56 |
| 1000 | 6.47 / 17.4 | 54 | 1301 | -0.028 | 0.017 | 2.00 / 2.10 | 0.22 / 0.17 | 0.38 |
| 1500 | 6.29 / 17.7 | 54 | 312 | -0.012 | 0.000 | 1.85 / 1.93 | 0.02 / 0.11 | 0.41 |
| **1999** | 6.36 / 17.6 | 54 | **132** | -0.015 | **0.000** | 2.32 / 2.45 | 0.04 / 0.14 | **0.34** |

- **Worked (hardware):** 54/54 at every checkpoint 100-1999 (sprint5: two checkpoints); self-contact only in `stress_latency40` (beyond the trained 30 ms), 4658 -> 132 samples; 12/12 field dashes without self-contact, readiness READY (sprint5 NOT READY); rear calf past the real stop 34 % -> 0 % from `model_1500`; leg saturation at 7 m/s 0.56 -> 0.34; stand posture 0.05-0.08 rad; no falls.
- **Did not work (gait):** stance stayed 32-38 ms at every speed (target 45-120 ms), flight 0.4-0.5, roll sd ~2 deg at 5-7 m/s; diagonal correlation fell (gallop from 4.5 m/s, ~0 at 5-7 m/s after `model_1000`). `diag_pair_state` / `stance_duration` at their weights did not move the stride. Overspeed worse (5.0 cmd -> 5.3-5.5). Speed drifted 6.5 -> 6.3 m/s over the run; field ladder 5.8-6.0 (sprint5 6.1-6.2). Yaw at 6.3 m/s unchanged (~0.25 of the safe target).
- `model_0` (donor after one update with the std unfreeze) is not representative (gallop everywhere, 52/54).

### 28.2 100 m sprint test, 3 models (`scripts/sprint_eval/`, 70 runs each)

Tool: the `sprint_eval_dhav1w.py` bundle in `scripts/sprint_eval/` (its `_scene_builder.py`, `custom_eval_dhav1w.py` and `eval_policy_dhav1w.py` paths patched for the subfolder). Flat at 4 / 5 / 6 / 6.5 m/s stick; 11 terrains x 2 difficulties x 3 seeds at a 6 m/s stick; no heading correction. Results: `analysis/sprint_eval/full_{s6_1999,s6_500,s4_300}/sprints.csv`. Clean pass = 100 m, no fall, no trunk contact, `on_terrain_frac` >= 0.8.

| | S6 `model_1999` | S6 `model_500` | S4 `model_300` (submitted) |
|---|---|---|---|
| Failures (fell / trunk / stalled) | **7 / 70** | 14 / 70 | 26 / 70 |
| Clean terrain passes | **52 / 66** | 41 / 66 | 32 / 66 |
| Terrain runs with roll or pitch >= 45 deg | **3** | 9 | 14 |
| Median terrain drift | **2.8 m** | 5.2 m | 5.6 m |
| Average terrain speed (finished) | 3.91 m/s | 4.04 | **4.48** |
| Flat 100 m at 6.5 stick (top) | 18.4 s (6.28) | 18.3 s (6.37) | **17.2 s (6.35)** |
| Flat drift at 5 / 6 / 6.5 stick | 8.1 / 6.2 / 1.8 m | 0.4 / 12.4 / 5.7 m | **0.8 / 1.2 / 1.0 m** |

Clean passes out of 3 (F = fell / trunk / stalled; "left" = finished off the terrain strip):

| Terrain | Diff | S6 1999 | S6 500 | S4 300 |
|---|---|---|---|---|
| slope | 0.5 | **3/3** | 0/3, 3 F (fell at 59 m) | 0/3, 3 F (trunk) |
| slope | 1.0 | 0/3, left (turned sideways) | 0/3, left | 0/3, 3 F (fell at 3.5 m) |
| stairs | 0.5 | **3/3** | 1/3, 1 F | 0/3, 3 F (first step) |
| stairs | 1.0 | 0/3, 3 F (trunk at ~4.5 m) | 0/3, 3 F | 0/3, 3 F |
| steps | 0.5 | **3/3** | 1/3, 1 F | 0/3, 3 F (trunk) |
| steps | 1.0 | 1/3, 1 F (fell at 59.5 m) | 0/3, 2 F | 1/3, 2 F |
| side_slope | 1.0 | **3/3** | 0/3, 2 F | 0/3, 3 F |
| obstacles | 0.5 | 2/3, 1 F (trunk) | 2/3, 1 F | 1/3, 2 F |
| obstacles | 1.0 | 0/3, 2 F (trunk) | 0/3, 1 F | 0/3, 3 F (fell) |
| random_rough | 0.5 / 1.0 | 3/3 / 2/3 | 3/3 / 3/3 | 2/3 / 0/3 (left) |
| rubble | 0.5 / 1.0 | 3/3 / 2/3 (roll 45 deg) | 3/3 / 2/3 | 2/3 / 2/3, 1 F |
| waves | 0.5 / 1.0 | 3/3 / 3/3 | 3/3 / 3/3 | 0/3 (left) / 3/3 |
| perlin, washboard, ridges, side_slope 0.5 | | all 3/3 | all 3/3 (ridges 1.0: 2/3) | all 3/3, fastest |

### 28.3 Decision

- **Submit S6 `model_1999`** for the real run: a quarter of the current submission's failures, the only model clearing medium slope / stairs / steps and hard side slope, 54/54, no wheel contact up to 30 ms latency, calf inside its stop. Cost: ~1 s slower over 100 m than S4 `model_300` (18.4 vs 17.2 s in the sprint test; 17.6 vs 17.1 s in eval v3) and 6-8 m uncorrected drift on flat at 5-6 m/s.
- S4 `model_300` stays the fallback for a perfectly flat, groomed surface only.
- **Still broken for every model:** hardest stairs (trunk at the first step), hardest obstacles, hardest slope (turns sideways, leaves the strip).
- **Sprint7:** heading hold on rough ground and slopes; recover flat speed (~17 s) without losing robustness; a gait change needs stronger terms (or CaT style constraints) than sprint6's; hard stairs / obstacles need a longer history.

## 29. `highspeed_stride3_gait_sprint7` (variant A): results (12 Nov): ❌ no gain on hard terrain, worse than S6 `model_1999`

Run `highspeed_stride3_gait_sprint7/phase3/2026-11-12_11-50-06` (warm start S6 `model_1999`, `--max_delay 6`, 2000 iterations, 3 h 12 min). What changed: CHANGES §19; plan: project doc `claude/sprint7-plan.md`. Eval v3 (`--vmax 7.0`) every 200 iterations (`analysis/leaderboard/2026-11-12_11-50-06__model_*_jit/`), the 70-run sprint test on 400 / 600 / 1200 / 1400 / 1999 (`analysis/sprint_eval/s7_*`), training log `logs/console/sprint7_A.log`.

### 29.1 Eval v3

| it | top / 100 m | gate | latency-40 self samples | worst calf margin | past stop | roll sd 4/5/6/7 | diag corr 4/5/6/7 | leg sat 7 m/s | 4.5 / 5.0 cmd -> vx | field ladder |
|---|---|---|---|---|---|---|---|---|---|---|
| S6 1999 | 6.36 / 17.6 | 54 | 132 | -0.015 | 0 | 1.25/2.08/2.32/2.45 | .47/.04/.09/.14 | 0.34 | 5.07 / 5.53 | 5.92 |
| 200 | 6.26 / 18.0 | 54 | 84 | -0.019 | 0.014 | 1.06/2.01/2.26/2.45 | .76/.37/.28/.20 | 0.27 | 4.44 / 5.04 | 5.79 |
| 400 | 6.42 / 17.7 | 54 | 92 | -0.037 | 0.021 | 1.23/2.20/2.45/2.51 | .47/.22/.19/.18 | 0.30 | 4.77 / 5.26 | 5.99 |
| 600 | 6.42 / 17.7 | 54 | 60 | -0.037 | 0.018 | 1.28/2.17/2.41/2.57 | .52/.32/.25/.21 | 0.30 | 4.72 / 5.23 | 5.92 |
| 800 | 6.21 / 18.1 | 54 | 95 | -0.023 | 0 | 1.01/1.89/2.16/2.37 | .56/.34/.26/.17 | 0.25 | 4.57 / 5.10 | 5.73 |
| 1000 | 6.32 / 18.0 | 54 | 701 | -0.039 | 0.020 | 1.01/1.99/2.15/2.41 | .48/.24/.22/.15 | 0.24 | 4.81 / 5.21 | 5.85 |
| 1200 | 6.45 / 17.7 | 54 | 17 | -0.044 | 0.019 | 1.23/2.01/2.20/2.38 | .50/.23/.17/.15 | 0.26 | 4.82 / 5.22 | 5.99 |
| 1400 | 6.44 / 17.7 | 54 | **0** | -0.037 | 0.018 | 1.10/1.90/2.21/2.45 | .47/.19/.14/.14 | 0.24 | 4.83 / 5.24 | 5.88 |
| 1600 | 6.23 / 18.5 | 54 | 97 | -0.028 | 0.012 | 1.25/2.17/2.34/2.59 | .44/.02/.09/.10 | 0.21 | 5.04 / 5.33 | 5.85 |
| 1800 | 6.22 / 18.6 | 54 | 173 | -0.012 | 0 | 1.26/2.10/2.41/2.66 | .41/-.01/.03/.06 | 0.20 | 4.94 / 5.26 | 5.75 |
| 1999 | 6.23 / 18.7 | 54 | 1015 | -0.018 | 0 | 1.23/2.06/2.24/2.48 | .41/-.07/.04/.05 | 0.21 | 5.08 / 5.38 | 5.70 |

54/54, no falls, 12/12 field series and READY at every checkpoint. `model_1400` is the first policy with no self-contact in any rollout, the 40 ms latency stress included. Eval v3 terrain checks are cleaner from 1200 (10 cm rough PASS, curbs PASS from 1400, 10 cm blocks without leg hits; S6 1999 had 14). The trot partly came back early (diag corr at 5 / 6 m/s 0.37 / 0.28 at 200, 0.34 / 0.26 at 800) and faded after ~1000. Speed fell to 6.2 m/s / 18.5-18.7 s late. Roll sd at 6-7 m/s, overspeed at 4.5-5 m/s and yaw at speed did not change. `model_0` (donor after one update with the std unfreeze) is not representative.

### 29.2 100 m sprint test (70 runs)

Clean = 100 m, no fall, no trunk contact, `on_terrain_frac` >= 0.8.

| | S6 1999 | S7 400 | S7 600 | S7 1200 | S7 1400 | S7 1999 |
|---|---|---|---|---|---|---|
| Failures / 70 | **7** | 11 | 11 | 13 | 15 | 10 |
| Clean terrain / 66 | **52** | 45 | 40 | 42 | 44 | 47 |
| Roll / pitch >= 45 deg | **3** | 4 | 10 | 7 | 4 | 10 |
| Flat 100 m at 6.5 stick | **18.4 s** | 18.4 | 18.6 | 18.8 | 18.8 | 19.4 |
| Flat drift at 5 / 6 / 6.5 stick [m] | 8.1 / 6.2 / 1.8 | 5.4 / 3.7 / 0.1 | 2.1 / 0.4 / 3.3 | 2.5 / 0.4 / 2.0 | 3.0 / 2.8 / 0.4 | **0.7 / 1.2 / 0.6** |
| stairs 0.5 | **3/3** | 3/3 | 2/3 | 0/3 (trunk) | 0/3 (trunk) | 0/3 (trunk) |
| stairs 1.0 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| slope 0.5 | **3/3** | 0/3 (trunk) | 0/3 | 3/3 | 3/3 | 3/3 |
| slope 1.0 | 0/3 (off strip) | 0/3 (fell at 3.8 m) | 0/3 (fell) | 0/3 (fell) | 0/3 (trunk) | 0/3 (off strip) |
| obstacles 0.5 / 1.0 | **2/3** / 0/3 | 2/3 / 0/3 | 1/3 / 1/3 | 2/3 / 0/3 | 0/3 / 0/3 | 0/3 / 0/3 |
| steps 1.0 | 1/3 | 0/3 | 1/3 | 1/3 | 0/3 | 1/3 |

The other terrains (perlin, washboard, waves, ridges, rubble, side slope, random rough) are about the same for every model. Hardest stairs, obstacles and slope did not improve; medium stairs (from 1200) and medium obstacles (1400, 1999) got worse; only flat drift improved.

### 29.3 Training curricula (`sprint7_A.log`)

| it | cap stairs / obstacles / slope / slope_inv / rough [m/s] | stairs fall share | stairs speed / cap | slope fall | obstacle fall | terrain level mean |
|---|---|---|---|---|---|---|
| 100 | 1.5 / 3.25 / 3.5 / 3.76 / 4.0 | 0.23 | 1.20 | 0.14 | 0.04 | 5.5 |
| 400 | 1.5 / 3.25 / 3.5 / 5.0 / 4.0 | 0.39 | 1.10 | 0.19 | 0.08 | 7.0 |
| 1000 | 1.5 / 3.0 / 3.5 / 5.0 / 4.0 | 0.48 | 0.82 | 0.23 | 0.17 | 8.5 |
| 1999 | 1.5 / 3.0 / 3.5 / 5.0 / 4.0 | 0.47 | 0.71 | 0.26 | 0.16 | 9.6 |

The stairs cap never left its 1.5 m/s floor: about half of the episodes ending on the stairs column fell, all run long, and early on the robot ran faster than the cap (speed / cap 1.2), i.e. it did not slow down for the stairs. Slope and obstacle caps also stayed at or near their floors (the uphill pyramid rose to 5.0).

### 29.4 Analysis and decision

- Likely causes: (1) **no termination penalty** (CLAUDE.md trap): with a 1.5 m/s target the stairs column's per-step total is mostly penalties, so a fall costs nothing; (2) a blind robot meets a 15-17 cm riser at the stick's speed and feels it only at impact, with ~6 cm of swing lift; (3) the 1.5 m/s floor may itself be too fast for those risers.
- Worked: heading terms (flat drift), the touchdown-synchrony reward (early trot), self-contact (`model_1400`: none anywhere).
- **Decision: the submission stays S6 `model_1999`.** Sprint7 checkpoints have more sprint-test failures (10-15 vs 7) and are 0.4-1 s slower over 100 m.
- If hard terrain stays a goal: a fall penalty large enough that a fall never pays; a stairs floor cap <= 0.8 m/s; a privileged swing-clearance target that rises on stairs / obstacle columns (>= 0.15 m); hard-terrain episodes that start right before the first riser. First confirm against the problem statement how much 15 cm stairs / 18 cm blocks at full stick matter: the real run is a football field.

## 30. Team branches on 13 Nov: what the others did and found

From `git fetch origin` on 13 Nov; their own commit messages, model cards and committed CSVs, not re-run here unless stated. Project doc `claude/team-status-13nov.md`.

### 30.1 Soumil (`soumil_old`; `tg-teacher-wip` up to 9 Nov)

- **What:** Phase3 stages after `model_9799`: Sprint / Sprint2 on the evaluator's wheel contact with a skidding-wheel penalty (-> 11800); **Course**, terrain-capped target speeds that rise as the fleet earns them, the cap taken from the tile under the robot, obstacles to 20 cm (-> 13500, 14799); **Turn**, turning sprints and side pushes (-> 17000); Robust (12-riser stairs, bars column, dash lane, 3x brake). Then checkpoint soups (`scripts/soup_checkpoints.py`).
- **Submitted 12 Nov** (`e87fb74`, `f97068d`): the soup 13500 + 14799 + 17000 in `submission/` on `soumil_old` (`EstimatorMLPModel`, mirror, kp 40), `deploy.yaml` forward limit lowered 6.0 -> **5.0 m/s**.
- **Found** (xTerra's MuJoCo driver):
  - 100 m **18.25 +- 0.04 s** at cmd 5 (5.48 m/s average, top 6.07), 18.33 s at cmd 6; a soup beats every parent (19.44-19.58 s);
  - the 11-terrain sprint test: **14 failures / 67 runs at a 5 m/s stick, 20 / 67 at 6**;
  - suite 20/22 (both 2 m drops fall);
  - 250 N side push at 5 m/s recovered 4/4;
  - flat cmd 5 runs 5.73;
  - self-collision 0.4 % of steps in the 0 kg push.
- **His limits:** stairs at full speed fail every run (climbs 8-10 cm at 1 m/s); 18 cm blocks 3/3 fail at cmd 5; cannot climb a 25 deg slope; no heading hold (6-10 deg off after a push); a soup keeps only skills its parents share (the corridor skill of 15800 / 17000 is lost).

### 30.2 Arpit (`Arpit_MoE`)

- **What:** a Mixture-of-Experts actor (study M0-M4, then with the velocity estimator M0Est / M3Est / M3bEst; gate routing by speed band), 6 m/s curricula, then a chain of trot tasks resumed one from the next, 10-13 Nov:
  - Xml: diagonal trot;
  - Wide: wide symmetric stance, stance wheels paid for driving torque;
  - Barrier: speed-error barrier;
  - Exam: noise-free speed exam, yaw / lateral barriers;
  - Steady: settled exam with an acceleration floor, 4-20 cm obstacles, push recovery, gate entropy loss;
  - Stable: calf end-stop margin, wider stance, terrain-scaled yaw barrier;
  - StableRelax;
  - Straight: charges a persistent yaw-rate / lateral offset.
- **Found** (commit messages):
  - SprintTrotExam speed cap stuck at 4.9 m/s; the mean policy's at-cap error was 1.30 m/s in the first second after a command change and 0.32 once settled, hence the settled exam;
  - SprintTrotWide cap 4.7 -> 3.7;
  - `model_15800` bounds (three or four wheels up 72 % of the time above 4.2 m/s) and stalls at 4.6 m/s: its stance wheels turn at 33-35 rad/s, leaving 3.1-3.5 of 14 N m;
  - `model_12900` runs 100 m in 21.2 s;
  - the MoE gate entropy sat at 0.691 of 0.693 (no specialisation).
  - No results yet for Steady / Stable / Straight, and no submission on the branch.

### 30.3 Manit (`manit`)

- **What:** final models with checkpoint, JIT, params, model card and a 70-run sprint CSV each (`e01e851`, 13 Nov): `p8_4400` (Phase 8, "most stable"), `p8_4400_mirror` (same weights, mirror-symmetric actor; flat heading change 0-1 deg, was 42-78), `p10_400` (fastest).
- **Found** (his `tests/sprint_70.csv`, scored here with our rule: clean = 100 m, no fall, no trunk contact, on the strip):

| | fails / 70 | clean terrain / 66 | flat 100 m at 6.5 stick (top) | terrain avg | hardest slope | hardest stairs / obstacles |
|---|---|---|---|---|---|---|
| `p8_4400_mirror` | 8 | 48 | 22.5 s (4.75) | 3.27 m/s | **3/3** | 0/3 / 0/3 |
| `p10_400` | 11 | 38 | 21.4 s (4.97) | 3.52 | **3/3** | 0/3 / 0/3 |
| `p8_4400` | 12 | 42 | 22.3 s (4.85) | 3.37 | 0/3 (fell) | 0/3 / 0/3 |

Manit's own count of "0 falls" for the mirror model does not count trunk contacts; with them it is 8 / 70. His models are ~4 s slower over 100 m but the first to clear the hardest slope.

### 30.4 Deva (`deva`)

Wheel feed-forward for VPIES (an actor with a wheel feed-forward term, torque compensation, phases 1-2, smoothing over the observation history), 10-12 Nov; no results committed.

### 30.5 Where this leaves the submission

| | S6 `model_1999` (ours) | Soumil soup (submitted) | Manit `p8_4400_mirror` |
|---|---|---|---|
| Sprint-test failures | **7 / 70** (6 m/s stick) | 14 / 67 (5), 20 / 67 (6) | 8 / 70 |
| 100 m | 17.6 s (eval v3); 18.4 s (sprint test, 6.5 stick) | 18.25 s (his harness, cmd 5) | 22.5 s (sprint test, 6.5 stick) |
| Hardest slope | 0/3 (off the strip) | fails | **3/3** |
| Self-contact | none in the gate, 12/12 field dashes | 0.4 % of push steps | not reported |

The 100 m times come from different harnesses. Before the team picks one submission, run all candidates through the same three tests: eval v3, the 70-run sprint test at the same stick, and Soumil's `sim_gap_sweep.py` dash. No one has the hardest stairs or obstacles at full stick.

## 31. `highspeed_stride3_gait_sprint8` (A: 6 frames, B: 12 frames): results (14 Nov): ⚠️ trot back, launch and calf margin lost

Runs `highspeed_stride3_gait_sprint8/phase3/2026-11-13_10-09-04` (A) and `highspeed_stride3_gait_sprint8_hist12/phase3/2026-11-13_10-09-55` (B, warm start through `scripts/mjlab/extend_history.py --to 12`, exact: max output difference 5.9e-6), 1500 iterations each, `--max_delay 8`. What changed: CHANGES §21; plan: project docs `claude/sprint8-plan.md`, `claude/sprint8-implemented.md`; results `claude/sprint8-results.md`. Eval v3 (`--vmax 6.6`) every 200 iterations: `analysis/leaderboard/sprint8_{A,B}__model_*_jit/`, `analysis/stride_diag/sprint8_*`, `analysis/course100/sprint8_*`, `analysis/progress_sprint8_{A,B}.txt`; logs `logs/console/sprint8_{A,B}.log`.

### 31.1 Ladder (nominal; vx / diag corr / roll sd deg at the 4.0 … 6.5 commands)

| ckpt | 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 6.5 | top / 100 m | t90 | gate | calf |
|---|---|---|---|---|---|---|---|---|---|---|
| S6 1999 | 4.22/.47/1.2 | 5.07/.11/2.1 | 5.53/.04/2.1 | 5.84/.05/2.2 | 6.06/.09/2.3 | 6.24/.12/2.4 | 6.36 / 17.6 | 3.8 | 54 | −0.015 |
| A 800 | 4.11/.80/0.8 | 4.87/.65/1.0 | 5.53/.47/1.0 | 5.78/.42/1.1 | 5.71/.42/1.0 | 5.45/.40/1.0 | 5.47 / 20.3 | – | 54, gait gate PASS | −0.073 |
| A 1200 | 4.15/.72/0.5 | 4.91/.45/1.1 | 5.49/.30/1.2 | 5.87/.22/1.4 | 6.10/.17/1.6 | 6.20/.13/1.6 | 6.24 / 18.0 | 3.9 | 54 | −0.071 |
| A 1400 | 4.06/.81/0.9 | 4.76/.75/0.8 | 5.49/.52/1.2 | 5.91/.46/1.4 | 6.10/.44/1.4 | 6.10/.44/1.4 | 6.13 / 19.1 | 5.1 | 53 | −0.072 |
| B 600 | 3.98/.75/0.9 | 4.81/.52/1.7 | 5.38/.40/1.8 | 5.82/.29/2.1 | 6.13/.23/2.3 | 6.32/.19/2.3 | 6.35 / 18.2 | – | 54 | −0.066 |
| B 1000 | 4.18/.79/1.3 | 5.00/.66/1.6 | 5.54/.52/1.6 | 6.01/.40/1.7 | 6.27/.36/1.7 | 6.39/.36/1.7 | 6.44 / 18.5 | 5.4 | 54 | −0.070 |
| B 1200 | 4.07/.84/1.1 | 4.89/.62/1.8 | 5.59/.47/1.9 | 5.80/.49/1.7 | 6.07/.47/1.7 | 6.18/.49/1.7 | 6.24 / 19.2 | 5.6 | 54 | −0.072 |
| B 1400 | 4.06/.76/1.1 | 4.81/.65/1.3 | 5.20/.61/1.1 | 5.58/.53/1.2 | 5.80/.50/1.2 | 5.87/.52/1.1 | 5.96 / 20.5 | 6.9 | 53 | −0.070 |

### 31.2 What worked

- The per-second trot reward (`diag_touchdown_sync_rate`, +0.6) brought the diagonal correlation at 5-6.5 m/s from ~0.05 to 0.44-0.52 and the roll sd from 2.3 to 1.1-1.4 deg; the ladder reads "trot" at every rung from ~1000 iterations. Sprint5-7's gait terms never did this. B (12 frames) holds the trot ~0.1 higher and reaches it earlier (B 1000: 0.36 at the 6.5 command, 6.39 m/s top).
- The fixed tracking kernel: 4-5.5 m/s commands within 10 % (S6 overshot 10-13 %).
- Stand posture 0.05-0.07 rad, gate 54/54 to 1200 on both runs, no proxy falls, stress tests clean.

### 31.3 What failed, and why

1. **Launch.** t90 3.8 s (S6) -> 3.9 (A 1200) -> 5.1-6.9 s (A/B 1400); with 10 kg 5.2 -> 10-15.5 s (A 1400 payload dash 29.2 s). `launch_accel` with `a_ref` 5.0 pays 0.4 for the 2 m/s^2 launch where `a_ref` 2.0 paid 1.0: the change lowered the launch pay. `launch_transient` is −0.03 / s fleet-average, too small to matter. The 100 m loss (18.0-20.5 vs 17.6 s) is the launch, not the cruise.
2. **Calf margin −0.07 rad** at every checkpoint of both runs (S6 −0.015), `calf_end_stop` cost −0.01 -> −0.06 / s over the run. The action std grew 0.24 -> 0.43 (entropy 0.003); the noisier policy presses into the stop. Visible at iteration 200, before the gait changed.
3. **Learning rate.** The adaptive-KL schedule took the 3e-4 start to 1e-5 within the first iteration and held 2e-5..7.6e-5 all run (below the nominal 1e-4 of sprint5-7). The std did the exploring, not the learning rate.
4. Late checkpoints lose payload robustness: A 1400 stalls at 3.0 m/s with the COM 7 cm back (gate FAIL), both 1400s DNF the rear-COM 10 kg dash. Yaw at 5.9 m/s 0.17-0.28 of the safe target (unchanged). Grass 100 m 22.5-24.6 s (S6 19.3). Blocks course: 4 of 14 checkpoints fell at the 6.6 stick. Training fall share 10-15 % of episodes with the fall penalty on (55 deg cut; terrain level mean 0 -> 3.5).

### 31.4 Decision

No submission from this round. Keep for sprint9: the trot reward, the fixed kernel, the fall penalty, the 55 deg cut, 12 frames, donor B 1200 (the trot is already there). Revert: `launch_accel` to `a_ref` 2.0 (weight 3.0), `launch_transient` −2.0, std cap 0.35, entropy 0.001, lr schedule fixed at 1e-4. Add: CaT calf margin 0.05 / p_max 0.05 on the calf only; a dash-start lane with 8-11 kg fixed for the episode.

## 32. Path forward after the teammate review, the hidden check, and the actuator-constant question (14 Nov): no submission, option 2 chosen for planning

Discussion-only entry: no code, config or checkpoint changed in this step. Source for the hidden-check facts: the contact's answers as quoted in Soumil's `docs/rethink_2026-11-13.md` (`origin/soumil_old`), not yet confirmed by the contact directly.

### 32.1 What the hidden check is

- A short sprint with an uneven-ground test: about five cases, following the problem-statement specs "extended to realistic situations". No stairs.
- One fall or one self-collision in any case fails the whole submission. The same check gates the hardware run.
- Max speed is measured at the `deploy.yaml` forward limit.
- The leaderboard evaluator reads actuator values from `deploy.yaml`; the final evaluation uses the official constants. A participant asked on 10 Nov about editing them. Some leaderboard speeds, possibly the first team's 8.48 m/s, may come from edited constants and would not survive the final evaluation. The leaderboard only reports pass or fell.
- The contact answers within hours and reviews policies on request. Our team has not yet sent the questions.

### 32.2 Teammates (state 14 Nov)

| Who | Since 13 Nov | State |
|---|---|---|
| Soumil | Measured the submitted soup on xTerra's driver: ignores commands above 3 m/s, self-collides 0.25 times per 30 s in training, runs a 3.2 Hz bound with 120 ms stances. New `Phase4-Track` (plain velocity tracker, self-collision ends the episode) lost the fast gait (4.87 m/s at a 6 command). `Track2` fixes running off the terrain counting as a fall. | Right diagnosis, no fast policy yet |
| Arpit | Four more MoE SprintTrot variants (leg-sweep reward, stance-width penalty, gate routing). | No results posted |
| Deva | Wheel feed-forward VPIES phase 3; self-collision as termination. | No results |
| Manit, Umang | Nothing new since 13 Nov / 6 Nov. | Done |

No one on the team has a policy above 6.4 m/s, and no one has a policy known to pass the hidden check.

### 32.3 Why 6 m/s is our ceiling and what 8 m/s needs

Speed is wheel rolling (pinned near 3.3 m/s) plus the stance legs sweeping backward (about 2.6 m/s). Sweep speed is thigh angular speed times hip-to-axle height. Both our policies crouch (0.30 to 0.35 m hip-to-axle) and drive the sweep partly with the knee, the slowest motor (9.5 rad/s). A straight leg gives 0.47 m. At 0.45 m, 8 m/s needs about 10 rad/s of thigh, which is within the thigh torque budget at the speeds we already reach. A taller, thigh-driven stance is therefore plausible, and the judge allows changing the default joint positions (clarification 3). The nominal height and every height reference then have to be recomputed (clarification 8). Our rewards have never asked for height at speed; `base_height` tracks the 0.44 m nominal.

### 32.4 The three options and the decision

Option 1 (speed first, stability after) is rejected. Sprint5 `model_1900` reached 6.68 m/s and 16.5 s and then self-collided; sprint6 only became safe at 6.36 m/s. Safety has to be learned inside the gait, not added later, and a fast policy that fails the gate scores nothing.

Option 3 (stability first, speed after, sequentially) is rejected on time. A new gait regime takes about a week of staged runs, so it would reach the final with the 6 m/s model.

Option 2 (stable and faster in parallel) is chosen for planning, with one rule: the stability line always owns the submission, and the speed line is trained with the gate's constraints from iteration 0 (self-contact termination, CaT on calf, hip, tilt and wheel gap, fall penalty, payload corners, pushes at speed). The speed line is promoted only when it passes everything the stability line passes.

Planned runs, not started:
- Stability line (GPU 1): start from sprint8 B 1200 (trot, gate 54/54), A 1400 (zero self-contact) and S6 1999. Run a harsher battery than eval v3 with the contact's rules: any self-contact is a fail. Add self-collision as a polish termination, payload at the COM corners, pushes at every speed, low-noise polish. Target: zero self-contact and zero falls over hundreds of randomised rollouts at the full deploy range.
- Speed line (GPUs 2 and 3): warm start from B 1200 with 16 frames; envelope to 9 m/s; default pose raised so hip-to-axle goes from 0.35 to about 0.42 m (nominal recomputed); sweep and stride-length rewards replace cadence; trot reward fades above 6.5 m/s and a bound is allowed; all safety constraints on from iteration 0; kill at 600 iterations if speed has not passed 6.5 m/s.

### 32.5 Editing actuator constants to reach 8.4 m/s

Not an acceptable route, and not something to do. Editing the actuator values in `deploy.yaml` can move the leaderboard number, but the final evaluation uses the official constants, and the real robot's torque, velocity and PD values are fixed. A speed that depends on edited constants does not carry over to hardware or to the final evaluation. The judge's clarification 2 allows stricter or weaker limits only in training, with `deploy.yaml` keeping the real robot's values.

### 32.6 Architecture preference

Continue from the current models with targeted changes (default pose, sweep reward, stride reward, the existing warm start). The history change from 6 to 12 frames is an architecture change: it must be committed with the checkpoint it produces, and it is worth doing only if the speed line needs it. A full new architecture is held back until the warm-started speed run stalls, because it would relearn the safety from scratch.

### 32.7 Open items

- Send the contact the three questions: which case the soup fell and self-collided in; whether the ±7 / +14 cm COM shift is the payload's or the whole robot's; and whether max vx is measured at the `deploy.yaml` forward limit. Not yet sent.
- Choose which line starts first (harsh battery about half a day, speed task about a day). Not yet chosen.
- Nothing committed or pushed; no submission. Per the user: no submission now, and `deploy.yaml` and the submission are handled later.

## 33. Judge's messages so far (xTerra, recorded 14 Nov) and what follows from them

Discussion-only entry: no code, config or checkpoint changed. Messages as relayed by the user; item 2 is the 10 Nov message already summarised in §26.

### 33.1 The messages

1. **Actuator characterisation and final evaluation.** The leaderboard script currently reads the actuator values from `deploy.yaml` (known to xTerra). The final evaluation uses the correct configuration, the `dhav1w_constants` values, by default. A team is not disqualified for training with a different characterisation (torque-speed curve), but the evaluation uses xTerra's. That characterisation may not match the real hardware exactly; **the policy is expected to be robust to it**. The sim has a low weight: **focus on a good result on hardware.**
2. **10 Nov, 13:11 (Aerofreak):**
   - don't play with action scales unless the hardware effect is understood;
   - no point changing joint limits, torques and velocities in `deploy.yaml`, since the real robot has fixed constants; anything goes in training;
   - default joint positions may change;
   - kp / kd may go up or down (kp 40 / kd 1.0 is the only tested set; check the equations for oscillation or slow motion); **never wheel kd > 1.5**;
   - don't change observations;
   - policy rate 50 Hz;
   - history size / length is the team's choice;
   - nominal height follows the default joint positions.
3. The leaderboard has been updated.
4. xTerra will review policies soon: stability analysis from behaviour in sim, in front of everybody, for teams that agree (react to the message). No discussion of architecture or training setup, only inference from behaviour.
5. "Great to see our first 8 m/s mark." xTerra asks whether anyone has calculated the robot's actual speed limit ("would require some good mechanics").
6. Teams whose submission has not been evaluated should tag xTerra in their private thread.
7. Doubts are resolved in the second half.

### 33.2 What we infer

1. **The leaderboard number is not the score that counts.** Our final sim score uses xTerra's constants, whatever our `deploy.yaml` says. The hardware run (60 %) uses the real motors. A leaderboard speed that depends on edited actuator values (§32.1, §32.5) gains nothing at the final. The 8.48 m/s may or may not be such a case. Message 5 shows xTerra treats 8 m/s as a real mark, so we plan as if 8 is reachable, but we judge it only under the official constants.
2. **Robustness to the motor model is now an explicit requirement.** xTerra says its curve is an approximation and expects the policy to cope. Do not tune to the linear droop. Randomise in training:
   - stall torque and no-load speed per joint (about ×0.85–1.1);
   - optionally a slightly curved droop (the BP2 paper's voltage-limited curve, ref #20 in `claude/sprint9-8ms-plan.md`).

   Keep torque-speed headroom at the deploy command (the joint-utilisation constraint in the sprint9 plan). A policy that runs every motor at its limit in sim is the one that falls when the real curve is a little lower.
3. **Hardware first, sim second.** This confirms the 20-day plan rule: stability beats 0.2 m/s. The stability line owns the submission. The deploy forward limit should be the speed that is clean on grass with 10 kg and 0–40 ms latency, not the sim top speed. The 8 m/s speed line is worth running only with every safety constraint from iteration 0, and it is promoted only if it is as clean as the stability line.
4. **Kp / kd are a legitimate lever but a hardware risk.** At kp 40 the leg PD loop is soft: an estimated natural frequency of a few Hz against 4–5 Hz strides. Raising kp could help the fast thigh sweep, but it is untested on the robot. Try it only in a speed-line ablation, and say so in the model card. Wheel kd stays ≤ 1.5.
5. **The behaviour review is a free stability audit.** xTerra will judge from sim behaviour: falls, wobble, chatter, self-contact, posture at zero command. That is what our eval v3 measures (roll sd, contact chatter, calf stop, stand posture). Opting in gives early feedback on what xTerra considers unstable. Opt in with the stability-line candidate, not an experimental fast checkpoint.
6. **The speed-limit question is an opening for the report and novelty marks.** Our mechanics are already worked out: wheel ceiling 3.3 m/s under load, leg length capped at ~0.43 m by the calf stop, and 8 m/s needing the thigh at ~64 % of no-load with a 0.40 m leg (`claude/sprint9-8ms-plan.md` §1, `claude/theoretical-speed-limit.md`). A short write-up sent to xTerra shows the "good mechanics" they asked for.
7. **Get our submission evaluated.** The submitted Soumil soup is the only one on record. Tag xTerra in the private thread when the new submission is in, and check the updated leaderboard for our current place.
8. **Send our open questions now** so they are answered in the second half (§32.7):
   - which hidden case the soup fell and self-collided in;
   - whether the ±7 / +14 cm COM shift is the payload's or the whole robot's;
   - whether max vx is measured at the `deploy.yaml` forward limit;
   - whether a kp above 40 is acceptable on hardware.

### 33.3 Our position (14 Nov) and the rule "no fallback"

- **Facts.**
  - The last submission is Soumil's 3-model soup. On the public scoreboard it reached about 6.1 m/s and **fell**. Its `deploy.yaml` forward limit is 5.0, so it overspeeds by about 20 % at the limit.
  - We have no answers to the open questions (§32.7).
  - The problem statement makes the sim safety test a **pre-deployment gate on the `final.pt` in the repo**. Failing it means no hardware run, which is 60 % of the score. The driver cannot switch policies.
- **Rule from now on: there is no fallback policy.** One `final.pt` goes to the gate and to the field, so every pushed checkpoint must pass our worst-case gate. Speed work happens only inside a line that keeps the safety constraints on from iteration 0.
- **Gap found while re-reading the PDF.** The PDF says the robot's COM "could easily vary with at least ±7 cm in x & y and +14 cm in z". Read as the whole robot's COM, this is far harsher than what we train or test:

  | Setting | Whole-robot COM shift |
  |---|---|
  | Training (`pseudo_inertia`: trunk COM ±2.5 cm, z ±3 cm) | about ±1 cm |
  | Eval v3 (10 kg at ±7 cm) | ±2.1 cm |
  | PDF, whole-robot reading, 10 kg payload | needs the payload at ±23 cm x / y and +46 cm z |
  | PDF, whole-robot reading, 15 kg payload | ±18 / +35 cm |

  Until xTerra says otherwise, train and gate against the whole-robot reading.

## 34. Sprint9 and the hidden-check stand-in (implemented 14 Nov, not trained yet): worst case, envelope to 9 m/s, tracking 1-8 m/s

What changed: CHANGES.md §23. Plan: project doc `claude/sprint9-8ms-plan.md`. Every open question (§32.7) is taken at its worst:

- the check runs at the `deploy.yaml` forward limit, rough ground included;
- the COM shift is the whole robot's;
- the 250 N push comes at full speed;
- friction is 0.4-1.2;
- a full-yaw turn comes at speed;
- the stick is slammed;
- latency is 0-40 ms;
- kp / kd are unchanged.

### 34.1 The stand-in (`scripts/hidden_gate_dhav1w.py`) on S6 `model_1999` at 6.0 m/s, 3 seeds per case

Result folder: `analysis/hidden_gate/gait_sprint6__model_1999_jit/`. **NOT READY: 19 of 42 gate rollouts failed.**

| case | pass | what failed |
|---|---|---|
| slam, rough, blocks, grass, push, push_mid, brake | 2 / 3 each | same-side wheels touching (FL-RL or FR-RR) at 22-38 ms latency; one blocks run also reached 58 deg |
| turn, mu 0.4, mu 1.2 | 1 / 3 each | the same wheel-wheel contact |
| payload 10 kg / 15 kg at a whole-robot-COM corner | **0 / 3 each** | rolls over (70-74 deg) within the first metres, any latency |
| slalom, stand | 3 / 3 | |

Tracking ladder: within 5 % at 1, 3 and 6 m/s. It overshoots by 8 % at 2 m/s, 5.5 % at 4 m/s and 10.7 % at 5 m/s on the nominal world.

Reading:

1. **Self-contact under latency** is the most common failure. Training had 5-20 ms of leg latency and none on the wheels. Eval v3's field worlds stopped at 20 ms, so the gate never saw it.
2. **The whole-robot COM reading of the PDF** puts a 10 kg box 23 cm to the side and 46 cm above the COM. No policy of ours has trained with anything like it (training moved the whole COM by about 4 cm). If the hidden check means this, every current checkpoint fails it.
3. Overshoot at mid speeds is what the submitted soup showed (6.1 m/s at a 5.0 limit).

Sprint9 trains exactly these: W1 payload, W4 latency on every group, W5 self-contact termination, T1-T3 tracking.

### 34.2 How to run (cluster, `dhav`)

```bash
# donor: sprint8 B model_1200 (12 frames), copied to the cluster run folder
D=logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint8_hist12/phase3/2026-11-13_10-09-55
python -m pytest tests/test_sprint9.py -q
# GPU 1: Sprint9 (12 frames)
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint9-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint9 --logger tensorboard --device cuda:0 --headless \
  --warm_start $D/model_1200.pt 2>&1 | tee logs/console/sprint9.log
# GPU 2: Sprint9Tall (taller default pose, exact warm start)
python scripts/mjlab/shift_default_pose.py $D/model_1200.pt --to tall          # -> model_1200_tall.pt
CUDA_VISIBLE_DEVICES=2 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint9Tall-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint9_tall --logger tensorboard --device cuda:0 --headless \
  --warm_start $D/model_1200_tall.pt 2>&1 | tee logs/console/sprint9_tall.log
# GPU 3: Sprint9Hist16 (16 frames)
python scripts/mjlab/extend_history.py $D/model_1200.pt --to 16                # -> model_1200_h16.pt
CUDA_VISIBLE_DEVICES=3 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint9Hist16-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint9_hist16 --logger tensorboard --device cuda:0 --headless \
  --warm_start $D/model_1200_h16.pt 2>&1 | tee logs/console/sprint9_hist16.log
# every 200 iterations: the gate (quick), then the full gate at several limits on the best checkpoints
python scripts/hidden_gate_dhav1w.py --policy <run>/model_N_jit.pt --vmax 6.5 --seeds 3 --workers 8
python scripts/hidden_gate_dhav1w.py --policy <run>/model_N_jit.pt --vmax 6.5 7.0 7.5 8.0 8.5 --seeds 30 --workers 8
```

Do not pass `--max_delay`: the latency (0-40 ms, every group) is in the env cfg.

**Watch** in TensorBoard:

- `Curriculum/speed_envelope/envelope_hi` and `envelope_v_top`: the top should climb from 6.9;
- `Curriculum/target_caps/cap/*`;
- `Episode_Termination/self_contact`: it should fall toward 0;
- `Episode_Termination/fell_over`;
- `Episode_Reward/fall_penalty`;
- `Metrics/twist/cruise_badness_worst`;
- `Loss/cat_delta_mean`.

**Kill** at iteration 600 if the stand-in at 6.5 m/s (3 seeds) is worse than S6, or if self-contact terminations are still > 2 % of episodes.

**Submit** only a checkpoint that is `READY` at 30 seeds. Set `deploy.yaml` `lin_vel_x` max to the highest READY limit, not the trained 9.0 (`deploy.yaml` is written at training start with the envelope maximum).

### 34.3 First launch (14 Nov, ~310 iterations): stopped and restarted

The runs at iteration ~310 were all three on commit `190927b`.

**Speed collapsed:**

| | sprint9 | tall | hist16 |
|---|---|---|---|
| eval-dash mean speed, first 18 s from standing at a 6.3-6.9 command | 3.9 | 1.9 | 2.8 |
| share of episodes on flat ground that fell | 0.34 | 0.28 | 0.24 |

For comparison, the donor's dash averages about 5.7 m/s.

**Envelope stuck:** the envelope top stayed at 6.9 (`envelope_v_top` 3.9-4.6).

**Causes:**

1. **Envelope measurement bug.** `speed_envelope_follow` averaged rough-column dashes, which are paid to slow down. Fixed: flat columns with payload <= 10 kg only (test added).
2. **The latency jumped every 5 ms physics step.** mjlab redraws the lag each step when `delay_update_period` is 0, so 0-40 ms became out-of-order target replay. Now the lag is held for 1000 physics steps (5 s), staggered per env. This is closer to a real bus and to the stand-in, which holds one latency per run.
3. **The whole-robot COM payload started too hard.** It now ramps from a quarter of the shift box to the full box over 1000 iterations (was half the box -> full over 300).

## 35. Sprint9 results and Sprint10 (15 Nov)

### 35.1 Sprint9 results

Training: base and hist16 finished 3000 iterations; tall about 2800. Under the full training randomisation, the eval-dash speed and the envelope measure read low. The envelope top never left 6.9, because `v_top` (4.1-4.7) was sampled over robots with up to 10 kg and friction 0.25.

**Hidden-check stand-in, 3 seeds per case, 42 gate rollouts per limit:**

| model | limit | failed | falls | self-contact | did not finish | 100 m slam |
|---|---|---|---|---|---|---|
| sprint8 B `model_1200` (donor) | 5.5 | 18 | 5 | 15 | 1 | 19.2 s |
| **Sprint9 `model_2700`** | 5.5 | **7** | **0** | 2 | 6 | **18.3 s** |
| Sprint9 `model_2700` | 6.0 | 10 | 0 | 6 | 6 | 17.8 s |
| Sprint9 hist16 `model_2400` | 5.5 | 11 | 0 | 3 | 6 | 20.0 s |

Tall: eval-dash speed below zero (it went backwards or stalled), so the variant was dropped.

**Sprint9 `model_2999`, 10 seeds per case at 5.5 m/s:**

| result | cases |
|---|---|
| 10 / 10 | slam, brake, push, push_mid, turn, slalom, mu 0.4, mu 1.2, stand |
| 7 / 10 | grass (3 self-contacts) |
| 4 / 10 | rough (4 self-contacts, 1 fall, 2 below 70 % progress) |
| 4 / 10 | blocks (4 self-contacts, 1 fall, 2 below 70 % progress) |
| 0 / 20 | payload 10 / 15 kg at a whole-robot COM corner (7 falls, 13 did not finish) |

- All the self-contacts are the same-side front and rear wheels (FL-RL, FR-RR).
- The "below 70 % progress" runs are the trained rough-ground slowdown (about 3.7 m/s at a 5.5 stick). The stand-in fails them; as far as we know, the hidden check does not.

**Payload diagnosis** (`model_2999`, payload10, three corners):

- The robot rolls 6-14 deg toward the loaded side and yaws toward it at 0.2-0.3 rad/s against the driver's stick. One run commanded -0.51 rad/s and turned +0.20.
- It curves: 360 deg in one run, with 11-33 m of lateral drift.
- In 2 of 3 runs it then rolls over (72-73 deg).
- The training yaw disturbance (±1.5 N·m) is below the estimated pull of a 7 cm lateral COM (2-3 N·m, from the uneven rolling drag).

### 35.2 Sprint10 (implemented, CHANGES.md §24)

Warm start from the best Sprint9 checkpoint (2700 or 2999, whichever has fewer non-payload falls at 10 seeds).

| What | Change |
|---|---|
| H1 | Steady yaw disturbance ±1.5 -> ±4.0 N·m; zero share 0.3 -> 0.2. |
| H2 | `heading_hold` -1.0 -> -2.5; heading-hold dashes 0.25 -> 0.45 of the dash episodes. |
| H3 | Payload corners 0.3 -> 0.5 of the payload robots; the COM box starts at 0.75 of full size and reaches full size at iteration 300. |
| S1 | Envelope top measured only on robots with <= 2 kg and friction >= 0.5; margin 0.6 -> 0.5. |
| Gap variant | CaT wheel-gap margin 0.03 -> 0.06 m, look-ahead 0.04 -> 0.06 s; `self_collision` -3 -> -10. |
| Spread variant | Default pose with the front wheels 2 cm forward and the rear wheels 4 cm back, same height: FL/FR (0.5912, -1.4343), RL/RR (0.9389, -1.2977). |

More on the Spread variant:

- Same-side wheel centres go from 0.537 to 0.597 m apart.
- The rear lever arm to the COM goes from 0.277 to 0.317 m (Lan et al., Biomimetics 2026).
- Nominal height unchanged; rear calf 0.36 rad from the training stop.
- Exact warm start with `shift_default_pose.py --to spread` (target difference ~1e-9).

Tasks: `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10{,Gap,Spread}-Dhav1w-Phase3`, 2000 iterations each, one per GPU.

## 36. The speed probe (`Sprint10Speed`, implemented 15 Nov): can we reach 8+ m/s under the official constants?

**Question.** Does our network and gait family run 8+ m/s with xTerra's motor constants? Our tops have stayed near 6.4 m/s since sprint4 (6.49, 6.68, 6.36, 6.44). Sprint9 never commanded more than 6.9.

**Design.** One run: `xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed-Dhav1w-Phase3`, warm start Sprint9 `model_2999`, 3000 iterations. It removes everything that held speed back and keeps everything that keeps the robot physical. Unchanged: motor constants, kp / kd, action scales, joint limits, observations.

**Command envelope.**

- Fixed schedule: 6.8 m/s, +0.2 every 100 iterations, up to 9.5 (paused while the at-cap fall share is >= 15 %). The stick always asks for more than the robot reaches.
- More dash lanes:

  | lane | old share | new share |
  |---|---|---|
  | dash episodes | 0.35 | 0.55 |
  | eval dashes | 0.15 | 0.30 |
  | standing | 0.2 | 0.1 |
  | step starts | 0.25 | 0.15 |

**Pay.**

| term | change |
|---|---|
| `sprint_speed` | weight 1 -> 3, ceiling 9.5 |
| `directional_progress` | rate 10 |
| `overspeed` | -4 -> -1 |

**Motors at 90 %.**

- `calf_speed_reserve` u0 0.8 -> 0.9.
- New `thigh_speed_reserve` (u0 0.9).
- Leg-stroke pay cap 4.5 -> 6.0 m/s.
- Stride-frequency charge 4.2 -> 5.0 Hz.

**Gait freedom.**

- `base_height` fully relaxed at speed, so the robot may run taller.
- Trot reward 0.6 -> 0.2.
- `energy_eff_run` 1.5 -> 0.5.

**Mild world.**

- Terrain: flat 0.78, rough (5 cm) 0.12, the rest 0.10.
- Payload 0-10 kg; whole-robot COM shift x0.3 (the eval-v3 reading).
- Latency 0-20 ms; motors x0.95-1.05; friction 0.6-1.2; pushes 50-150 N; yaw moment ±1 N·m.
- Kept: fall penalty, 55 deg cut, self-contact termination, CaT.

**Reading the result.** Tested with the stand-in (`--only slam`) and its tracking ladder up to the limit, at limits 7, 7.5, 8, 8.5 and 9:

- If 100 m slams and ladder rungs reach >= 7.5 m/s without falls, the gait has room: bring robustness back stage by stage (HORIZON), keeping the speed.
- If it plateaus near 6.5-7 m/s with the stick at 9 and both motors free to 90 %, the limit is the gait itself. The next step is a gait change (spread / tall pose trained long, or imitation-then-relaxation of a reference bound), not more fine-tuning.

## 37. Sprint9: full results, what worked, what failed (15 Nov)

Runs, all warm-started from sprint8 B `model_1200` (12 frames), on commit `90bdc3c` (after the restart fixes of §34.3):

- `highspeed_stride3_gait_sprint9/phase3/2026-11-14_20-15-29` (base, 3000 iterations);
- `..._sprint9_hist16/...` (16 frames, 3000 iterations);
- `..._sprint9_tall/...` (tall default pose, about 2800 iterations).

The first launch (`190927b`, about 310 iterations) was discarded: §34.3. Stand-in results are in `analysis/hidden_gate/{s8B_1200,s9_latest,s9h16_latest,s9_2999,s9_2700_s10}/` on the cluster.

### 37.1 Training, end of run

| run | it | eval-dash mean speed (18 s from standing) | `envelope_hi` / `v_top` | flat fall share | self-contact vs time-out (ended episodes) | episode length |
|---|---|---|---|---|---|---|
| base | 2999 | 4.9 m/s | 6.9 / 4.15 | 0.30 | 0.30 vs 2.52 | 1265 |
| tall | 2811 | -1.1 m/s | 6.9 / -1.00 | 0.12 | 0.17 vs 2.52 | 1378 |
| hist16 | 2827 | 4.1 m/s | 6.9 / 4.30 | 0.30 | 0.52 vs 2.70 | 1212 |

These numbers include every training randomisation: whole-robot COM payloads up to 15 kg, friction down to 0.25, motors x0.85, 0-40 ms latency. So they understate the nominal robot. The envelope top never left its 6.9 start (§37.4, failure 1).

### 37.2 Hidden-check stand-in, 3 seeds per case (42 gate rollouts per limit)

| model | limit | failed | falls | self-contact | did not finish | slam 100 m |
|---|---|---|---|---|---|---|
| sprint8 B `model_1200` (donor) | 5.0 | 17 | 5 | 14 | 2 | 20.1 s |
| sprint8 B `model_1200` | 5.5 | 18 | 5 | 15 | 1 | 19.2 s |
| sprint8 B `model_1200` | 6.0 | 21 | 4 | 18 | 2 | 18.8 s |
| **Sprint9 `model_2700`** | 5.0 | **8** | **0** | 2 | 6 | 19.5 s |
| **Sprint9 `model_2700`** | 5.5 | **7** | **0** | 2 | 6 | 18.3 s |
| **Sprint9 `model_2700`** | 6.0 | **10** | **0** | 6 | 6 | **17.8 s** |
| Sprint9 hist16 `model_2400` | 5.0 | 10 | 0 | 2 | 6 | 20.4 s |
| Sprint9 hist16 `model_2400` | 5.5 | 11 | 0 | 3 | 6 | 20.0 s |
| Sprint9 hist16 `model_2400` | 6.0 | 11 | 0 | 0 | 6 | 20.3 s |

The slam is 100 m from standing with the stick slammed, on a random worst-case world. For reference, S6 `model_1999` at 6.0 m/s (§34.1): 19 / 42 failed. The tracking ladder had no falls on any model.

**Sprint9 `model_2700`**, 3 seeds:

- At 5.5 m/s, every case passes except blocks (2/3) and the payload corners (0/6, all "did not finish", no fall).
- At 6.0 m/s, rough also drops to 2/3.

### 37.3 Sprint9 `model_2999`, 10 seeds per case at 5.5 m/s

| case | ok | falls | self-contact | did not finish | below 70 % progress |
|---|---|---|---|---|---|
| slam, brake, push, push_mid, turn, slalom, mu04, mu12, stand | 10/10 each | 0 | 0 | 0 | 0 |
| grass (2 cm bumps, mu 0.4-0.6) | 7/10 | 0 | 3 | 0 | 0 |
| rough (10 cm, full stick) | 4/10 | 1 | 4 | 0 | 2 |
| blocks (6-10 cm, full stick) | 4/10 | 1 | 4 | 0 | 2 |
| payload 10 kg at a whole-robot COM corner | 0/10 | 3 | 0 | 7 | 0 |
| payload 15 kg at a whole-robot COM corner | 0/10 | 4 | 2 | 6 | 0 |

- **Self-contacts:** every one is front and rear wheel on the same side (FL-RL or FR-RR). Latencies ranged from 13 to 38 ms.
- **"Below 70 % progress":** these runs slowed to about 3.7 m/s at a 5.5 stick on rough ground. That is the slowdown we trained on purpose (the per-column reward cap). The stand-in fails it; the hidden check presumably does not.

**Payload corner diagnosis** (`model_2999`, payload10 at 5.5 m/s, three corners):

| corner (whole-robot COM shift) | roll mean | yaw rate | driver yaw command | outcome |
|---|---|---|---|---|
| rear-right | +6 deg | -0.29 rad/s | ~0 | spun 360 deg, ended 9 m behind the start and 33 m sideways |
| front-right | +14 deg | -0.20 rad/s | +0.29 | curved to -142 deg, fell (72 deg roll) |
| rear-left | -12 deg | +0.20 rad/s | -0.51 | curved to +79 deg, fell (73 deg roll) |

The robot leans and turns toward the loaded side and ignores the driver's yaw command. Once the curve is tight, it falls outward. The estimated yaw pull of a 7 cm lateral COM (uneven rolling drag) is 2-3 N·m; the training yaw disturbance was ±1.5 N·m. `model_2700` did not finish these runs without falling; `model_2999` falls in 7 of 20.

### 37.4 What worked

1. **Robustness under the worst-case reading of every open question.** Measured against the donor at 5.5 m/s:
   - falls: 5 -> 0;
   - self-contacts: 15 -> 2;
   - failed rollouts: 18 -> 7 / 42.

   Pushes at full speed, full-yaw turns, slalom, friction 0.4 and 1.2, braking, standing with a payload and a push, and the slammed stick are clean in 10 / 10.
2. **Speed kept on the nominal-like case.** The slam 100 m is 18.3 s at 5.5 and 17.8 s at 6.0, as fast as S6 (17.6 s eval v3). The training eval-dash number (4.9) only looked low because of the randomisation.
3. **Held latency (5 s per draw) plus self-contact termination.** Same-side wheel contacts went from 9 of the 14 cases (S6) to rough, blocks and grass only.
4. **The heavy payload no longer rolls the robot over in the first metres.** S6 and sprint8 B fell at 0.3-2 m/s; Sprint9 runs 4.1-4.3 m/s (heading still fails, see below).
5. **Tracking ladder:** no falls at any rung on any Sprint9 model.
6. **Exact warm-start tools:** `extend_history.py --to 16` (6e-6) and `shift_default_pose.py --to tall` (1.8e-7).

### 37.5 What failed

1. **The envelope never rose (6.9 all run), so Sprint9 never trained above 6.9 m/s.**
   - First launch: a bug. Rough-column dashes, which are paid to slow down, were in the sample.
   - After the fix: `v_top` was still sampled on robots with up to 10 kg and friction 0.25. It read 4.1-4.7 m/s while the robot ran 6.1 on the stand-in.
   - Fixed in Sprint10 (<= 2 kg, mu >= 0.5) and replaced by a fixed schedule in the speed probe (§36).
2. **Heading under an off-centre payload.** All 20 corner runs fail (§37.3): the robot curves toward the load against the stick and, in 2999, falls. Addressed by Sprint10 H1-H3 (yaw moment ±4 N·m, `heading_hold` -2.5, heading dashes 0.45, corners 0.5).
3. **Same-side wheel contacts on uneven ground:** 11 of the 15 non-payload failures at 10 seeds. Addressed by Sprint10Gap (CaT gap 6 cm / 60 ms) and Sprint10Spread (same-side wheels 6 cm further apart).
4. **Everything at full strength at once.** The first launch collapsed the dash speed to 1.9-3.9 m/s with flat falls of 24-34 %. Three causes:
   - the per-step latency redraw;
   - the payload ramp too fast;
   - the envelope bug.

   This is the "direct wide DR" failure described by HORIZON (arXiv 2606.05143).
5. **Tall default pose:** the eval-dash speed was negative by the end, so the robot stalled or went backwards. Combined with the full worst-case randomisation, the new pose was not learnable in 3000 iterations. Dropped.
6. **16-frame history:** no gain over 12 frames. It was slower (slam 20.0 s vs 18.3 s at 5.5), worse on rough (0-2/3), and trains about 20 % slower. Dropped.
7. **Later checkpoint not better.** `model_2999` falls in the payload cases where `model_2700` only failed to finish. Pick checkpoints by the stand-in, not the last one.

### 37.6 Lessons

- Measure the envelope (or any "what can the robot do" signal) only on nominal-like robots. Otherwise the randomisation sets the curriculum.
- Add hard randomisation in stages, each kept only if falls and the previous setting's speed hold (HORIZON gate).
- Change one thing per run when the question is new. Tall was confounded with the full worst-case randomisation, so its failure says nothing about the pose alone.
- Keep the 70 % progress rule out of the verdict for terrain where the robot is trained to slow down. Report it separately.

## 38. Speed probe and Speed2 results, motor usage, and Speed3 (15 Nov)

### 38.1 Probe stage 1 (`Sprint10Speed`) and stage 2 (`Sprint10Speed2`)

- Probe `model_700` / `model_1000`: slam 16.0 s, holds 7.07-7.09 m/s at a 7 command, 7.11 at 7.5, 0 falls. The envelope sat at 7.0 from iteration 110 (at-cap fall share 0.15-0.23 against a 0.15 gate), so `model_1000` was no faster than `model_700`.
- Speed2 (warm start from probe `model_1000`, envelope start 7.2, fall gate 0.30). Stand-in at an 8 m/s limit (10 seeds):

  | checkpoint | slam mean | held at 8 cmd (nominal / worst) | roll sd at 8 | clean |
  |---|---|---|---|---|
  | 400 | 16.52 s | 7.18 / 6.93 | 2.18 | 10/10 |
  | **700** | **16.13 s** (best 14.66) | **7.38 / 7.06** | **2.13** | 10/10 (9/10 at 8.5) |
  | 800 | 16.41 | 7.31 / 7.05 | 2.55 | 9/10 |
  | 900 | 16.69 | 7.10 / 6.93 | 3.49 | 10/10 |
  | 1000 | 17.00 | 7.16 / 6.83 | 2.44 | 10/10 |
  | 1100 | 17.67 | 6.75 / 6.43 | 2.52 | 10/10 |

- **What failed:** the fixed schedule paused only on at-cap falls. It reached 8.4 at iteration 700 and 9.2 at 1130 while the robot held ~7.4. Most fast commands became unreachable, the tracking pay went flat, and the policy drifted to a slower, safer gait (model_1100: −6 % tracking at 7 m/s, slope d0.5 falls at 5 m instead of 54 m). Stopped at ~1130. **Best: `model_700`.**
- Manit 70-run test at 6 m/s: probe `model_1000` 20 falls (slopes 6/6, stairs 6/6, waves d1 3/3, obstacles / steps d1), flat 5.68 / 6.14 m/s at 6 / 6.5 with < 2 m drift. Arpit `model_33196`: 11 falls, top 5.6 m/s, yaw bias −40 to −60 deg.

### 38.2 Motor usage (`scripts/motor_usage_dhav1w.py`, new), Speed2 `model_700`, steady part of a 100 m dash

| | v6 | v7 | v8 (7.36 held) | v8 + 10 kg (5.83 held) |
|---|---|---|---|---|
| total positive power | 659 W | 751 W | 793 W | 745 W |
| wheel speed / on curve | 85 % / 99 % | 85 % / 100 % | 85 % / 100 % | 80 % / 95 % |
| thigh on curve; swing torque p95 | 17 %; 89 % | 35 %; 100 % | 42 %; 100 % | 25 %; 97 % |
| thigh stance power mean / p95 | 106 / 192 W | 100 / 194 W | 107 / 194 W | 117 / 192 W |
| calf > 90 % speed | 0 % | 4 % | 7 % | 8 % |
| calf stance torque p95; braking | 81 %; −43 W | 94 %; −13 W | 98 %; −6 W | 100 %; −104 W |
| no wheel down / each wheel down | 64 % / 14 % | 62 % / 13 % | 62 % / 12 % | 63 % / 16 % |

Reading:

- The wheels are maxed (fixed constants).
- The thigh is at peak torque in swing (reversing the leg, −71 to −78 W braking) and at peak power in stance. The calf is not the main limit without payload.
- With 10 kg the knee is the wall: the calf sits at stall-level torque catching landings, and the speed stops at ~5.8 m/s whatever the command.
- The gait is a bouncing run (62 % airborne).
- Raising every motor's limit from 90 % to 98 % of no-load would add only ~0.1-0.2 m/s (~0.2-0.4 with 10 kg). Only the calf ever crosses 90 %, and it has 2-10 % torque left there.
- Kinematic ceiling of this gait family: wheel 3.3 m/s + thigh sweep (≤ ~70 % of no-load under load, 13.3 rad/s × 0.358 m) + knee ≈ 8.1-8.6 m/s.
- The speed levers were checked against the rules (project doc `claude/judge-rules.md`):
  - stride shaping, knee fold, flight and the 90 → 95 % reserve are free;
  - a new default pose conflicts with the README start in `INIT_STATE`;
  - thigh kp is allowed by the judge but breaks our kp / kd = 40 / 1.0 rule.

### 38.3 Speed3 (`HighSpeedStride3GaitSprint10Speed3`, implemented 15 Nov): stride + payload

Warm start from Speed2 `model_700`. Changes (CHANGES.md §27):

| group | change |
|---|---|
| E | envelope follows the measured at-cap speed (`speed_envelope_follow`, ≤ 2 kg, mu ≥ 0.5, margin 0.5, start 7.8, max 9.0, fall gate 0.30), so it can no longer run away |
| S1 | new `airborne_share_excess` (−3): no-wheel-down share above 40 % |
| S2 | new `stance_brake_power` (−0.5): landing braking of the grounded legs |
| S3 | `soft_landing` ×2 |
| P | payload 5-11 kg on 70 % of robots, whole-robot COM box ×0.6, corners 0.3 |
| L | `launch_accel` a_ref 3, weight 4 |
| T | terrain flat 0.70, slopes and obstacles back in the mix |

Unchanged: network, observations, kp / kd, motor constants, 90 % reserve.

Targets (stand-in + motor usage):

- no-payload held speed ≥ 7.5 m/s;
- 10 kg held speed ≥ 6.5 m/s;
- airborne < 45 %;
- calf stance torque p95 < 90 % with 10 kg;
- 0 falls.

### 38.4 Full log for 15 Nov: what was run, what failed, what was corrected

**Runs and checkpoints**

| run | task | warm start | GPU / envs | iterations | outcome |
|---|---|---|---|---|---|
| Probe stage 1 | `...Sprint10Speed-...` | Sprint9 `model_2999` | 2 / 8192 | 0-~1000, stopped | envelope stuck at 7.0 from iteration 110; `model_700` ≈ `model_1000` |
| Speed2 | `...Sprint10Speed2-...` | probe `model_1000` | 2 / 8192 | 0-~1130, stopped | best `model_700`, then slower |
| Speed3 | `...Sprint10Speed3-...` | Speed2 `model_700` (copied to `~/best/` on the cluster) | 2 / 8192 | started | see §38.3 |

**Results by evaluation** (all in the leaderboard harness)

1. Stand-in, slam + tracking ladder (`hidden_gate_dhav1w.py --only slam`):

   | policy | limit | slam mean | held at the limit (nominal / worst) | roll sd | clean |
   |---|---|---|---|---|---|
   | probe 700 | 7.0 / 7.5 | 16.05 / 16.01 s (3 seeds) | 7.065 / 6.78 at 7; 7.11 / 6.78 at 7.5 | 2.5-3.1 | 3/3 |
   | probe 1000 | 7.0 | 16.92 s (10 seeds; 16.2 on seeds 0-2) | 7.09 / 6.81 | 2.7-2.9 | 10/10 |
   | probe 1000 | 8.0 | 17.02 s | 7.14 / 6.79 | 2.9-3.1 | 10/10 |
   | Speed2 400-1100 | 8.0 | see §38.1 | | | |
   | Speed2 700 | 8.5 | 16.20 s | 7.39 / 7.06 | 2.2-2.5 | **9/10**: seed 6 trunk on the ground, FL calf / hip contact |
   | Speed2 1100 | 9.0 | 17.57 s | 6.74 / 6.41 | 2.6-2.8 | 10/10 |

   - Tracking ladder of Speed2 700 from 1 to 7 m/s: within 3 % at 3, 5, 6 and 7 m/s, +5-7 % over at 1, 2 and 4 m/s.
   - The probe overshot +8 % at 6 m/s.

2. Manit 70-run terrain test (`sprint_eval_dhav1w.py --vmax 6`):

   | policy | falls (FELL + TRUNK) | flat avg at a 6 / 6.5 cmd | notes |
   |---|---|---|---|
   | Arpit `model_33196` | 11 | 5.04 / 4.80 | top 5.62 m/s; yaw bias −40 to −60 deg on almost every run (30-75 m drift); slope d0.5 falls at 21 m; stairs fail |
   | probe `model_1000` | 20 | 5.68 / 6.14 (drift < 2 m) | slopes 6/6, stairs 6/6, waves d1 3/3, obstacles / steps d1; on rough ground drift 20-85 m (no heading hold) |
   | Speed2 `model_1100` | ≥ 9 (output cut off) | – | slope d0.5 falls at 5 m, slope d1 at 3 m |

3. Motor usage: §38.2. On the old S6 `model_1999` at 6 m/s:
   - thigh 9 % of peak power;
   - calf 34 %, on its curve 33 %;
   - wheels on their curve 94 %;
   - 639 W in total.

**What failed, and the correction**

| # | what failed | cause | correction |
|---|---|---|---|
| 1 | Probe envelope stuck at 7.0 for ~900 iterations | at-cap fall share 0.15-0.23 ≥ the 0.15 gate | Speed2: start 7.2, gate 0.30 |
| 2 | Speed2 envelope ran away to 9.2 while the robot held ~7.4; the policy got slower after iteration 700 | the schedule only checked falls, never the reached speed | Speed3: `speed_envelope_follow` (top = measured at-cap speed + 0.5, never above what nominal robots reach) |
| 3 | My earlier claim that the gait ceiling was ~5.1 m/s dash speed | read from the training dash metric (DR robots + launch) | stand-in: probe `model_700` holds 7.1 m/s, Speed2 `model_700` 7.38 |
| 4 | My claim that the thigh has ~170 W spare (from S6) | S6 used 9 % of thigh power; Speed2 `model_700` already runs the thigh on its curve 42 % of the time, at peak in both stance and swing | measured per checkpoint with `motor_usage_dhav1w.py` before choosing levers |
| 5 | My claim that the calf is the main wall | without payload the calf crosses 90 % only 7 % of the time; it is the wall only with 10 kg (landings) | Speed3 targets landings (S1-S3) and payload (P) |
| 6 | Gate loop on `model_<N>.pt` produced empty folders | the gate loads only TorchScript for this non-MLP actor; the jobs were also killed silently | use `model_<N>_jit.pt`; run in tmux |
| 7 | The comparison grep showed stale numbers | `probe_*` also matched the old `probe_now` folder; a single-`--vmax` run writes `gate.md` without a `v<v>/` subfolder | label runs per checkpoint; read `<label>/gate.md` or `<label>/v*/gate.md` |
| 8 | Videos showed the robot in a black void | `--model .../xmls/dhav1w.xml` has no floor or lights (same trap as the 7 Nov invalid run) | `--model .../xmls/scene_flat.xml` (or `scene_uneven.xml`); `MUJOCO_GL=egl`, 640×368; one at a time (shared scene file) |
| 9 | `scp` failed with "cluster-host: No such file" | a literal `<cluster-host>` placeholder | `scp '192.168.104.73:~/rith-hsl/videos/m1000/*.mp4' ...` |
| 10 | WSL runs of Manit's test were killed | 7.4 GB WSL memory with many workers | `--jobs 4` on the PC, or run on the cluster (`--jobs 8`, 70 runs in ~2 min) |

**What worked**

- Freeing the speed: the probe (sprint_speed ×3, envelope to 9.5, base height free at speed, motors to a 90 % reserve, mild world) lifted the held speed from ~6.4 to 7.1 m/s, and Speed2 to 7.38 m/s. Best 100 m was 14.66 s, with 0 falls on the 8 m/s stand-in.
- Speed2 kept getting steadier until iteration 700: roll sd at 7 m/s went 2.7 → 1.9 deg, and tracking at 7 m/s −0.2 %.
- Testing each checkpoint (stand-in + Manit + motor usage) instead of trusting the training metrics. The training dash metric and the envelope both misled this session.

## 39. Speed3 stalls; Speed4 (payload, push, random rough at `model_700`'s speed), 15 Nov

### 39.1 Speed3, iterations 0-380

- `envelope_v_top` (the at-cap dash speed of nominal robots in training) went 6.66 → 6.07 at iteration 89, then sat at 6.2-6.3 up to iteration 380. The envelope stayed at its 7.8 start.
- `airborne_share_excess` (−0.23) and `stance_brake_power` (−0.19) never shrank. The gait did not flatten; the policy only paid the penalties and lost ~0.4 m/s.
- Speed3b (same, with the probe's payload) was not started.
- Before stopping Speed3, check its 10 kg speed (`motor_usage --payload 10` on `model_300`/`400`), since that was its goal. `v_top` measures only robots of ≤ 2 kg.

### 39.2 Why `model_700` drifts sideways on rough ground

- Manit's test (probe `model_1000`, same family) ran flat with < 2 m drift. On rough ground it drifted 20-85 m with a same-sign yaw (+20-36 deg on every random-rough run).
- The actor is blind and has no absolute heading. It sees only the yaw rate (IMU), so a bump that turns it is never undone unless the policy learned to hold heading. The real driver can steer back; the 100 m test may not.
- Training gave it little reason to hold heading:
  - rough ground was 12 % of training;
  - speed there was paid only up to 5.0 m/s (obstacles 4.5);
  - `heading_hold` was −1;
  - the yaw disturbance was ±1 N·m.
- The hips, which counter sideways kicks, do 1-3 % of their power.

### 39.3 Speed4 (`HighSpeedStride3GaitSprint10Speed4`), warm start Speed2 `model_700`

Team request: keep this speed and optimise payload and push; no slopes or stairs; random rough 30-40 %.

Built on Speed3, which keeps the measured-speed envelope (start 7.8, max 9.0) and the stronger launch:

| group | change |
|---|---|
| S | `airborne_share_excess` removed; `stance_brake_power` −0.25; `soft_landing` −0.004 |
| T | slopes and stairs removed (with their stick / yaw caps and promotion bar); flat 0.55, random rough 0.38 (0.5-6 cm), obstacles 0.07; reward speed caps start at rough 6.0, obstacles 5.0 |
| P | 0-10 kg on 70 %, corners 0.3, whole-robot COM box ×0.6 ramped from 0.5 over 800 iterations |
| D | pushes 100-250 N for 0.1 s with no relax at speed; yaw moment ±3 N·m; `heading_hold` −2.5 |

Targets:

- no-payload held speed ≥ 7.2 m/s;
- 10 kg held speed ≥ 6.0 m/s;
- random rough ≥ 5.5 m/s with drift < 10 m;
- 250 N push at speed with 0 falls.

## 40. Results 15 Nov (evening), team decision on terrain, and what worked / what failed so far

### 40.1 Team decision: terrain scope

**Remove slopes and stairs, and obstacles above 13 cm,** from training and from what we optimise and score against.

- The problem statement asks for "flat + uneven terrain, up to ~10 cm obstacles". It does not mention slopes or stairs.
- Speed4 already drops slopes and stairs.
- Training obstacles are 2-10 cm (`obstacle_height_range` (0.02, 0.10)), already under 13 cm. Keep any future obstacle / step terrain at ≤ 13 cm.
- In Manit's 70-run test, read the `slope_*`, `stairs_*` and steep `side_slope_d1_*` runs as out of scope. The obstacles and steps runs stay in scope.

### 40.2 Speed3 `model_300`: the real test contradicts the training metric

`motor_usage_dhav1w.py --v 8 --payload 10`:

| | Speed2 `model_700` | Speed3 `model_300` |
|---|---|---|
| no payload, 8 m/s command, steady | 7.36 m/s, 793 W | **7.44 m/s**, 825 W |
| 10 kg, 8 m/s command, steady | 5.83 m/s, 745 W | **6.15 m/s** (+0.32, +5.5 %), 776 W |
| calf on its curve (no payload / 10 kg) | 38 % / 39 % | 46 % / 53 % |
| wheel speed with 10 kg | 80 % | 75 % |

- `envelope_v_top` in the log stayed at 6.15-6.40 from iteration 89 to 499. It measures in training (DR motors, latency, pushes; mixed commands; end of the launch), not steady-state running, so it read as a stall while the robot actually got faster with payload.
- **Speed3 keeps running.** Next: test checkpoints 400 and 500 (stand-in + payload).
- §39.1's "stop Speed3" is withdrawn.
- Speed3b was never started.

### 40.3 Speed2 `model_700`: Manit 70-run test at a 6 m/s command, 22 falls

| group | result | notes |
|---|---|---|
| flat (4) | 4/4 | 5.68 m/s avg at a 6 command, 6.07 at 6.5; drift 1-5 m |
| random rough, perlin, waves, washboard, rubble (30) | **30/30** | avg 3.6-5.1, top 5.0-6.3 m/s |
| ridges (6) | 5/6 | d1 s1 trunk hit at 16 m |
| side slope (6) | d0.5 3/3, d1 0/3 | d1 falls within 5 m (out of scope, 40.1) |
| **obstacles (6)** | **2/6** | falls at 6-16 m (in scope) |
| steps (6) | 4/6 | d1 s1 / s2 fall (in scope) |
| slopes (6), stairs (6) | 0/6, 0/6 | fall within 3-8 m (out of scope) |

- **In scope:** 7 falls in 46 runs, all on obstacles, steps and ridges d1.
- **Drift comes with top speed, not with a fixed bias.** Runs that reach ~6.2 m/s drift 25-78 m (obstacles d0.5 s0 53 m, washboard d1 53 m, rubble d1 s1 78 m, steps d0.5 33-39 m, ridges d1 s2 51 m). Runs that stay at 5-5.5 m/s drift < 10 m. The yaw goes both ways (−64 to +54 deg): bumps at top speed knock the heading and nothing turns it back (blind actor, yaw rate only, weak `heading_hold`).
- Same level as probe `model_1000` (20 falls).

### 40.4 Architecture of the current line (unchanged since Sprint9)

- **Inputs:** a 12-frame (240 ms) term-major history of gyro, gravity, joint positions and velocities, last action and the 6-D command.
- **Velocity estimator:** MLP 256-128 ELU that estimates the base velocity, trained on the simulator's true velocity.
- **Actor:** mirror-equivariant MLP 512-256-128 ELU (`VelocityEstimatorMLPModel`) on the history plus the estimate, 16 actions.
- **Critic:** MLP 512-256-128 on privileged observations.
- **Learning:** PPO with constraints-as-terminations (`CaTVelocityEstimatorPPO`); std cap 0.4, fixed lr 1e-4.
- **No observation normaliser,** no RNN, CNN or attention.

### 40.5 What worked so far

| what | evidence |
|---|---|
| The speed probe's "free the speed" set: more stick (envelope to 9.5), motors to 90 % reserve, stroke pay to 6 m/s, stride to 5 Hz, base height free at speed, less CoT pay, `sprint_speed` ×3, mild world | held speed ~6.4 (sprint4-9) → 7.1 m/s (probe) |
| Loosening the probe's envelope fall gate (Speed2) | 7.1 → **7.38 m/s** held at `model_700`, 100 m 16.13 s mean, 14.66 s best, 10/10 at 8 m/s |
| Warm starts from the best checkpoint | every stage kept the previous gait |
| The 12-frame history, velocity estimator, mirror actor and CaT (Sprint9 on) | 0 falls on flat in every stand-in since; tracking within 3 % at 3-7 m/s |
| Training on payload (Speed3) | 10 kg speed 5.83 → **6.15 m/s** at `model_300`, no loss without payload |
| Uneven ground | 30/30 on random rough, perlin, waves, washboard and rubble (`model_700`) |
| Testing every checkpoint (stand-in, Manit, motor usage) | caught Speed2 getting slower after 700, and Speed3 being better than its log |
| `motor_usage_dhav1w.py` | showed wheels maxed, thigh at peak, knee as the payload wall, 62 % airborne; levers chosen from data |

### 40.6 What failed so far

| what | why | what we do now |
|---|---|---|
| Probe envelope stuck at 7.0 | fall gate 0.15 | Speed2 gate 0.30 |
| Speed2 after iteration 700 (7.38 → 6.75 m/s by 1100) | the fixed schedule ignored the reached speed and ran to 9.2 | the envelope follows the measured speed (Speed3/4) |
| Speed3's `airborne_share_excess` | the share never dropped (penalty flat at −0.23); the gait did not flatten | removed in Speed4 |
| Trusting training metrics (dash speed, `envelope_v_top`) | randomised robots, mixed commands, launch included | decide only on the stand-in, Manit test and motor usage |
| Slopes and stairs | 0/12 (`model_700`), trained 2 % each | out of scope (40.1) |
| Obstacles / steps | 2/6 obstacles, 4/6 steps; trained 4 %, paid ≤ 4.5 m/s | Speed4: more obstacles (proposed 12 %), cap 5.0 |
| Heading on rough ground at top speed | 25-78 m drift | Speed4: `heading_hold` −2.5, yaw moment ±3 |
| Payload with the earlier lines | S9 2999 0/20 payload cases; `model_700` 5.83 m/s with 10 kg | Speed3 / Speed4 train payload (ramped in Speed4) |
| Pushes at speed | trained only 50-150 N, relaxed at speed | Speed4: 100-250 N, no relax |
| Tall pose variant (Sprint9), my earlier claims (5.1 m/s ceiling, spare thigh power, calf as the main wall) | see §37, §38.4 | dropped / corrected with measurements |

## 41. Why Speed3's envelope froze at 7.8, and the ratio envelope for Speed4 (15 Nov)

- **What happened:** Speed3's `envelope_v_top` stayed at 6.1-6.4 for 750 iterations, so the envelope never left its 7.8 start. Meanwhile the stand-in showed the robot improving: `model_500` holds 7.61 m/s at an 8 command.
- **Cause:** `speed_envelope_follow` compares an absolute training speed with the envelope. In training, the at-cap robots are still pushed (50-150 N every 4-8 s), yawed, delayed (0-20 ms) and motor-randomised. They are commanded 6.8-7.8 m/s and charged for running above 1.02 × command. So the training speed reads ~1.3 m/s under the clean stand-in, and `v_top + 0.5` (6.7) never reached 7.8.
- **Consequence:** Speed3 cannot train above 7.8 m/s. It keeps polishing payload and steadiness, but it cannot push to 8+. Speed4 had the same rule.
- **Fix:** `speed_envelope_ratio` (new, `mdp/curriculums.py`). It uses the same nominal at-cap samples (flat, ≤ 2 kg, mu ≥ 0.5, straight dash past the launch window, command within 0.5 of the top). It keeps an EMA of `mean(v_x) / mean(cmd_x)`, so the DR offset cancels. Every 100 iterations the top rises by 0.2 if the ratio is ≥ 0.80 and at-cap falls are < 30 %; otherwise it holds, and it is never lowered.
  - It cannot run away like Speed2: as soon as the robot stops following, the ratio drops.
  - It logs `envelope_ratio`, `envelope_v` and `envelope_cmd`.
- **Speed4** switches to it (start 7.8, max 9.5) and restarts from S3 `model_500`.
- **Calibration:** 0.80 is a first guess. Speed3 at the 7.8 top reads ~6.2 / ~7.3 ≈ 0.85 over its 6.8-7.8 band, and the narrower 0.5 band sits closer to the top. If `envelope_ratio` hovers just under 0.80 while the stand-in keeps improving, lower it to ~0.77.

## 42. Speed3 and Speed4 full results; what is good and bad so far (16 Nov)

### 42.1 Speed3 (envelope stuck at 7.8)

Stand-in slam at 8 m/s + motor usage at an 8 command:

| checkpoint | held at 8 (nominal / worst) | steady at 8 | 10 kg | slam | roll sd | clean |
|---|---|---|---|---|---|---|
| S2 700 (start) | 7.38 / 7.06 | 7.36 | 5.83 | 16.13 s | 2.13 | 10/10 |
| S3 300 | – | 7.44 | **6.15** | – | – | – |
| S3 400 | – | **7.71** | 5.88 | – | – | – |
| **S3 500** | **7.61 / 7.28** | 7.59 | 6.08 | **15.91 s** | 2.02 | 10/10 |
| S3 800 | 7.60 / 7.33 | 7.57 | 6.09 | 16.40 s | 2.46 | 10/10 |

- Speed3 was stopped after 800, since 500 → 800 brought nothing. Its envelope never left 7.8 (§41).
- Manit 70-run test at 6 m/s, S3 500:
  - 17 falls (S2 700: 22);
  - **in scope (no slopes, stairs or side slope d1): 6** (S2 700: 7), all on obstacles and steps;
  - uneven terrains 39/39;
  - passing runs: 53 vs 48, average 4.48 vs 4.55 m/s, drift 22.0 vs 18.4 m, |yaw| 21 vs 18 deg.

### 42.2 Speed4 (warm start S3 500; payload / push / random rough / heading; ratio envelope)

- The ratio envelope stepped 7.8 → 8.0 → 8.2 → 8.4 (the last step at ~1810), then held: the ratio was 0.77-0.80 against 0.80.
- The training speed (`envelope_v`) stayed at 6.2-6.5 m/s the whole run while the command rose to ~8.15.

Every checkpoint, stand-in slam at 8 m/s + motor usage (`air` = share of time with no wheel down):

| it | clean | slam s | held at 8 | worst at 8 | roll | steady 8 | 10 kg | air |
|---|---|---|---|---|---|---|---|---|
| 100 | 10/10 | 16.29 | **7.66** | **7.34** | 1.38 | **7.64** | 6.11 | 0.59 |
| 200 | 10/10 | 16.17 | 7.65 | 7.30 | 1.90 | 7.63 | **6.15** | 0.61 |
| 300 | 10/10 | 16.88 | 7.50 | 7.27 | 2.04 | 7.46 | 6.02 | 0.60 |
| 400 | 10/10 | 17.02 | 7.46 | 7.15 | 1.94 | 7.44 | 5.90 | 0.65 |
| 500 | 10/10 | 17.82 | 7.50 | 7.25 | 2.07 | 7.49 | 5.51 | 0.61 |
| 600 | 10/10 | 16.87 | 7.53 | 7.19 | 2.00 | 7.50 | 5.74 | 0.68 |
| 700 | 10/10 | 17.17 | 7.53 | 7.19 | 1.79 | 7.50 | 5.66 | 0.68 |
| 800 | 10/10 | 16.66 | 7.34 | 7.06 | 2.12 | 7.33 | 5.54 | 0.62 |
| 900 | 10/10 | 17.05 | 7.59 | 7.20 | 1.81 | 7.58 | 5.51 | 0.63 |
| 1000 | 10/10 | 16.31 | 7.32 | 7.11 | 1.98 | 7.30 | 5.64 | 0.58 |
| 1100 | 10/10 | 16.66 | 7.44 | 7.11 | 1.70 | 7.45 | 5.75 | 0.62 |
| 1200 | **9/10** | 16.53 | 7.11 | 7.00 | 2.68 | 7.16 | 5.64 | 0.59 |
| 1300 | 10/10 | 16.70 | 7.24 | 6.97 | 2.06 | 7.25 | 5.65 | 0.57 |
| 1400 | 10/10 | 17.12 | 7.21 | 6.96 | 1.64 | 7.20 | 5.67 | 0.58 |
| 1500 | 10/10 | 16.61 | 7.28 | 7.01 | 1.72 | 7.27 | 5.70 | 0.55 |
| 1600 | 10/10 | 16.60 | 7.58 | 7.19 | 1.60 | 7.55 | 5.69 | 0.63 |
| 1700 | **9/10** | 16.05 | 7.26 | 7.13 | 1.64 | 7.29 | 5.66 | 0.58 |
| 1800 | **9/10** | 15.98 | 7.41 | 7.21 | 1.62 | 7.40 | 5.66 | 0.60 |
| **1900** | 10/10 | **15.80** | 7.55 | 7.29 | **1.36** | 7.53 | 5.68 | 0.60 |
| 1999 | 10/10 | 16.19 | 7.36 | 7.15 | 1.75 | 7.36 | 5.70 | 0.57 |

Reading:

- **No speed gain.** The best held speed is at iterations 100-200 (7.66), essentially S3 500 (7.61). Later checkpoints wander between 7.1 and 7.6. The envelope at 8.4 kept the stick ~0.8 m/s above what the robot holds, so the ratio rule was too loose for this world.
- **10 kg regressed** from 6.1-6.15 (it 100-300) to 5.5-5.75 once the harder world took hold. That world had:
  - the COM ×0.6 ramp;
  - 100-250 N pushes at speed;
  - ±3 N·m yaw;
  - 38 % rough ground.

  The policy learned a more cautious gait, and our 10 kg test (centred load) does not reward that.
- **Steadiness improved.** Roll sd 1.36-1.75 late, against 2.0 for S3 500.
- **The launch improved late.** The slam at 1700-1900 is 15.80-16.05 s with ~7.4-7.55 held, so the faster times come from the start (stronger `launch_accel`). **S4 1900 has the best slam so far (15.80 s)** and the lowest roll (1.36).
- **New failures:** 9/10 at 1200, 1700 and 1800 (one slam run each).
- The airborne share stayed 0.55-0.68: no flattening without a dedicated term, as expected.
- The robustness Speed4 was built for (pushes, drift, obstacles) is **not measured yet**. The full worst-case stand-in and Manit's test are pending on S4 200, S4 1900 and S3 500.

### 42.3 Candidates for `final.pt` (pending robustness tests)

| candidate | strength | weakness |
|---|---|---|
| **S3 500** | fast (7.61), 15.91 s, 10 kg 6.08; Manit in-scope falls 6 | roll 2.02; drift 22 m on rough |
| **S4 200** | fastest held (7.65) and best 10 kg (6.15) | robustness unknown |
| **S4 1900** | best slam 15.80 s, steadiest (roll 1.36) | 10 kg only 5.68; 1700 / 1800 neighbours had 9/10 |

Saved on the cluster in `~/best/` (`s3_model_500`, `model_200`, `model_1600`; copy `model_1900` too).

### 42.4 What is good so far

- **Speed:** 6.4 (sprint4-9) → 7.38 (S2 700) → **7.6-7.7 m/s held** (S3 400 / 500, S4 100 / 200).
- **100 m from standing:** 16.13 → 15.91 → **15.80 s** (S4 1900). Best single run 14.66 s (S2 700).
- **10 kg:** 5.83 → **6.1-6.15 m/s** (S3 300 / 500, S4 100-200).
- **Stability:** every slam check 10/10 apart from 4 checkpoints at 9/10. Roll sd fell from 2.1 to 1.4.
- **Tracking:** within 5 % at 3-8 m/s from S3 500 on (at 8 m/s: −4.9 %).
- **Uneven ground** (random rough, perlin, waves, washboard, rubble, ridges d0.5, side slope d0.5): 39/39 for S3 500.
- **Process:** testing every checkpoint with three independent tests caught Speed2's regression after 700, Speed3 being better than its training log, and Speed4's 10 kg regression.

### 42.5 What is bad so far

- **Held speed has plateaued at ~7.6-7.7.** The gait family's ceiling is ~8.1-8.6. Wheels are maxed, the thigh is at peak, the knee is on its curve ~50 % of the time. 7.9+ needs a better stride, not more of the same training.
- **Envelope rules:** schedule (ran away) → absolute follow (froze at 7.8) → ratio 0.80 (stick 0.8 m/s above the robot). None of them tracked the real capability well. The training speed reads ~1.3 m/s low under DR.
- **A harder world costs payload speed:** Speed4's 10 kg speed fell by 0.4-0.6 m/s (the README's "too much DR … means slow").
- **Obstacles and steps:** 6 in-scope falls in Manit's test (S3 500). They need ~10 cm and are required by the problem statement.
- **Heading on rough ground at top speed:** ~20 m drift per 100 m. Speed4's heading terms are untested.
- **Flattening the stride by penalty** (`airborne_share_excess`) did not work. The airborne share stays ~0.6.
- **Training metrics are unreliable** (dash speed, `v_top`, `envelope_v`). Every decision needs the stand-in, Manit and motor usage.

### 42.6 Next

1. Run the robustness tests on S4 200, S4 1900 and S3 500: full stand-in at 7.5 m/s (pushes, payload corners, latency, friction, turn) and Manit at 6 m/s (in-scope falls, drift). Pick `final.pt` from these, plus the slam / 10 kg table.
2. Set the `deploy.yaml` forward limit to ~7.8-8.0. Above 8 m/s no model gains speed (S2 700: 7.38 at 8, 7.39 at 8.5), and the motors would run with no reserve.
3. For the next run, keep the world closer to Speed3's (payload at the probe's COM ×0.3, pushes ≤ 250 N only after the payload is learned), and take the heading and obstacle levers one at a time.

## 43. Speed-limit mechanics, the wheel-spin measurement bug, and the Manit in-scope table (16 Nov)

### 43.1 Speed-limit mechanics (hand calculation from the model files; project doc `claude/speed-limit-mechanics-16nov.md`)

- **Only the wheel motors push the robot forward.** A wheel rolls freely, so a leg cannot push the ground backward through it. Torque balance of one wheel over a stride gives `mean thrust = (4 / R)(13.8 − 0.345 · mean wheel joint speed) − 0.01 · m g / R`. It is zero at a mean wheel joint speed of 38.4 rad/s = 85 % of 45. `motor_usage` measured 85 % at 6, 7 and 8 m/s (§38.2).
- **The legs add speed, not force.** In stance without slip: `v = R · wheel joint speed + (h + R) · thigh rate + (h_knee + R) · calf rate`, with `h` the hip-to-axle height and `h_knee` the knee-to-axle height. The `+ R` is there because the wheel motor sits on the calf: a leg sweeping back carries the wheel round with it. Earlier sections used 0.358 m (hip to axle) as the thigh lever; the lever is hip to ground, 0.44-0.51 m.
- Checked in MuJoCo on `dhav1w.xml` (default pose, thigh 8 rad/s, wheels set for zero contact velocity): the formula gives 6.000 m/s for a 6.000 m/s base.
- **Estimate:** today's 7.6 m/s ≈ 3.0 (rim in stance) + 9.7 rad/s × 0.47 m. About 8.5-9.0 m/s is reachable with the official constants (rim 3.2 + 11 rad/s × 0.50 m + 0.3 from the knee). The leader's 8.43 fits without edited constants.
- **Where the missing ~0.8 m/s is:** a taller stance leg (+0.1 m/s per cm at 10 rad/s, and ~35 % less knee torque per newton); a faster thigh at touchdown (10 → 11 rad/s, +0.5 m/s), which needs a lighter swing leg (knee folded: inertia 0.17 → ~0.10 kg·m²) because the thigh is torque-saturated in swing; landing under the hip and pushing behind it (at 10 rad/s the thigh has ~20 N·m, so a 450 N stance load stalls the sweep if the wheel is more than ~4-5 cm ahead of the hip).
- These numbers are not yet measured on the current checkpoints: the stance values come from the new `stride_diag` table (§43.4).

### 43.2 Bug: "skid" and rim speed were computed from the wheel joint speed

- `scripts/stride_diag_dhav1w.py` (`long_slip = v_axle − omega · R`) and the rewards `wheel_brake` and `touchdown_rim_match` took `omega` = the wheel **joint** speed (wheel relative to its calf).
- What rolls on the ground is the wheel body's spin in the world: `wheel joint + thigh rate + calf rate + base rate about the axle`.
- So a clean, skid-free leg sweep of `w` rad/s was read as `0.086 · w` m/s of skid.
- Check in MuJoCo (thigh 8 rad/s, exact zero contact velocity): old "skid" 0.688 m/s, corrected slip 0.000 m/s.

Fix (CHANGES §34):

| where | change |
|---|---|
| `stride_diag_dhav1w.py` | slip uses the wheel body's absolute spin (`mj_objectVelocity` about the axle). The old number is kept as `stance_long_slip_joint_signed`. New stance speed budget per run (below) |
| `mdp/rewards.py` | new `wheel_spin_speed(asset, wheel_cfg, absolute)`; `wheel_brake` and `touchdown_rim_match` take `absolute_spin` (default False, so every existing task and checkpoint trains exactly as before) |
| `tests/test_sprint10.py` | `test_wheel_spin_speed_absolute` |

The stance speed budget (`diag.md`, `diag.json` → `gait.stance_budget`) is exact per sample:

`vx = wheel motor (joint speed × R) + carry (leg rotation × R) + stroke (hub swept back) + slip`

with the stance thigh and calf rates, hip-to-axle height, `(h + R) × thigh rate` and `(h_knee + R) × calf rate`, the wheel joint speed at touchdown and lift-off, the axle's fore-aft offset from the hip at touchdown and lift-off, and the normal force.

Not run yet: the reward change and its test need torch + mjlab (run `python -m pytest tests/test_sprint10.py -q` on the cluster). The recorder and the budget were run in MuJoCo on the robot model without a policy.

### 43.3 Earlier conclusions this touches

| earlier statement | status |
|---|---|
| §24: "stance skid +0.48-0.50 m/s, the grounded wheels brake"; "the thigh is braking (driven back by the skidding wheels)" | 0.5 m/s = 0.086 × 5.8 rad/s, and that policy's thigh p95 was 31 % of no-load = 5.9 rad/s. Probably leg rotation, not skid. Re-measure before reusing |
| §24: `v_body ≈ rim (2.9) + stroke (2.4) + skid (0.5)` | the third term is the carry (`leg rotation × R`), a real part of the speed |
| gait gate `rear_skid ≤ 0.5` | now on real slip; old diag folders are not comparable |
| sprint4 A4 (`wheel_brake` −3e-3 → −1e-2 "for the 0.5 m/s stance skid"), sprint8 G3 (`touchdown_rim_match` −3.0, `wheel_brake` −0.02) | both terms are still active with these weights in the Speed line (no later config changes them). With the joint speed they charge a skid-free landing at 10 rad/s as 0.86 m/s of mismatch, and a 450 N stance as 450 × 0.86 of "friction power". They tax swing-leg retraction and a fast stance sweep, the two things the speed needs. How large the charge is in training: read `Episode_Reward/touchdown_rim_match` and `Episode_Reward/wheel_brake` in the Speed3 / Speed4 logs |
| `wheel_brake` docstring: "a grounded wheel above ~3.4 m/s of hub speed always skids" | wrong for the same reason; docstring corrected |

For the next training stage: set `absolute_spin=True` on both terms in the new `*_env_cfg.py`.

### 43.4 Commands: measure S3 500 (cluster, `~/rith-hsl`, env `dhav`)

```bash
ls ~/best                                    # find the S3 500 TorchScript file
M=~/best/s3_model_500_jit.pt                 # adjust to the name ls shows
python scripts/stride_diag_dhav1w.py --policy $M --label s3_500_v8 --vmax 8 --only dash
python scripts/motor_usage_dhav1w.py --policy $M --label s3_500 --v 8 --payload 10
sed -n '/Stance speed budget/,/^## /p' analysis/stride_diag/s3_500_v8/diag.md
cat analysis/motor_usage/s3_500/usage.md
```

`--only dash` also runs `dash_pl10` (prefix match), which gives the 10 kg budget. Reading the table:

| column | if it reads | lever |
|---|---|---|
| hip-axle | under ~0.40 m | taller stance leg |
| thigh rad/s | under ~10.5 | faster retraction; fold the knee in swing |
| wheel rad/s TD | under ~38 | the wheel has not re-spun in the air (short flight or a low wheel command) |
| wheel rad/s LO | far under TD | the stance drains the wheel (long or heavy contact) |
| axle x from hip, TD | more than ~+0.05 m | lands ahead of the hip: the load stalls the sweep |
| slip | above ~0.2 m/s | real skid: `absolute_spin=True` on the two terms |
| knee term | ~0 | no knee push-off yet (needs the taller leg first) |

### 43.5 Manit 70-run test at a 6 m/s command, in-scope summary

In scope = all runs except `slope_*`, `stairs_*` and `side_slope_d1*` (§40.1): 55 runs. `ok`, speed, drift and |yaw| are over the in-scope runs that finished without a fall or trunk contact.

| model | all falls | in-scope falls | ok | avg m/s | drift m | \|yaw\| deg | in-scope failures |
|---|---|---|---|---|---|---|---|
| S2 700 | 22 | 7 / 55 | 48 | 4.55 | 18.4 | 18 | obstacles d0.5 s1, s2; obstacles d1 s0, s1; steps d1 s1, s2; ridges d1 s1 |
| **S3 500** | 17 | **6 / 55** | **49** | 4.49 | 18.5 | 17 | obstacles d0.5 s0; obstacles d1 s1, s2; steps d0.5 s2; steps d1 s0, s1 |
| S4 200 | 16 | 9 / 55 | 46 | 4.46 | 19.8 | 23 | random rough d1 s2; rubble d1 s0; obstacles d0.5 s0, s1; obstacles d1 s0, s1; steps d0.5 s0; steps d1 s0, s1 |
| S4 1900 | – | – | – | – | – | – | no `analysis/sprint_eval/s4_1900_v6/sprints.csv`: not run yet |

Reading:

- **Obstacles and steps are the whole problem.** On those 12 runs: S2 700 fails 6, S3 500 fails 6, S4 200 fails 7. On the other 43 in-scope runs: 1, 0 and 2.
- `obstacles_d1_s1` and `steps_d1_s1` fail on all three models. `obstacles_d1_s0`, `obstacles_d0.5_s0` and `steps_d1_s0` fail on two.
- **S3 500 is the only one clean on every uneven terrain** (random rough, perlin, waves, washboard, rubble, ridges, side slope d0.5: 43 / 43).
- **S4 200 is not better.** It has two new falls on uneven ground (random rough d1, rubble d1), which S2 700 and S3 500 pass. Its lower total (16) comes from out-of-scope runs: 7 falls there against 11 (S3 500) and 15 (S2 700).
- **Speed, drift and yaw are the same** within the spread: 4.46-4.55 m/s, 18-20 m of drift per 100 m, 17-23 deg. Speed4's heading terms show no effect at iteration 200; S4 1900 is the checkpoint that tests them.
- **Caution:** 3 seeds per terrain. 6, 7 and 9 falls out of 55 are not separable (a 2-3 run difference is within seed noise). The firm results are the obstacles / steps failure rate (~50 %) and the uneven-ground pass rate.
- The average of ~4.5 m/s at a 6 command is over all terrains; flat runs hold ~5.7 (§40.3).

Decision from this table: **S3 500 stays the `final.pt` candidate.** S4 200 is dropped unless the stand-in shows a push or payload gain. S4 1900 still needs this test.

### 43.6 Next

1. Run the Manit test on S4 1900 (`--vmax 6`, output `analysis/sprint_eval/s4_1900_v6`) and rerun the table.
2. Run §43.4 on S3 500 and read the stance budget.
3. Run `python -m pytest tests/test_sprint10.py -q` on the cluster.
4. Read `Episode_Reward/touchdown_rim_match` and `wheel_brake` in the Speed3 log to size the mis-charge.
5. Next training stage (from S3 500, Speed3's world): `absolute_spin=True` on both terms, plus the lever the stance budget points to. Obstacles and steps at ~10 cm need their own share of training: they fail half the time at a 6 command and the problem statement asks for them.

## 44. S3 500 motor usage at an 8 command, what it says about the stride, and Speed5 (16 Nov)

### 44.1 What was run

- The two new runs of §43.4 failed: `[ERROR] No deploy.yaml found`. `~/best/` keeps the yaml in `s3_params/`, and the loader looks for `deploy.yaml` or `params/deploy.yaml` next to the policy. Use the run folder (corrected commands in §44.6).
- So there is **no stance speed budget yet**. The `usage.md` printed was the earlier `motor_usage` run on the same checkpoint (Speed3 `model_500`, run `2026-11-15_04-10-15`). Everything below is read from it.

### 44.2 S3 500, 8 m/s command, no payload: 100 m in 14.82 s, steady 7.59 m/s

Totals: P+ 843 W, P− −350 W, mechanical CoT 0.49. Each wheel is down 12 % of the time, no wheel down 60 %.

Where the 843 W goes (per-motor mean × 4 motors × share of time):

| motor | stance | swing | total | note |
|---|---|---|---|---|
| wheels | – | – | 308 W | 85 % of no-load (38.3 rad/s), on the curve 100 % |
| thighs | 62 W | 187 W | 248 W | swing torque p95 100 %; **−299 W braked in swing** |
| calves | 40 W | 225 W | 264 W | swing speed 70 % mean, p95 96 %, above 90 % for 16 % of swing |
| hips | – | – | 20 W | |

| stance, per leg | value | reading |
|---|---|---|
| thigh speed | 60 % mean (11.4 rad/s), p95 72 % (13.7 rad/s) | already fast |
| thigh torque | 31 % mean (12 N·m), p95 56 %; on the curve 58 % of stance | at 60 % speed the curve leaves 40 %: the thigh is at its limit |
| thigh power | 129 W mean, p95 195 W (peak is 190 W) | power-limited |
| calf speed | 28 % mean (2.7 rad/s) | |
| calf torque | 64 % mean (51 N·m), p95 100 %; +84 W, −12 W | the knee carries the load and extends |

Reading:

1. **The wheels do exactly what §43.1 predicts:** 85 % of no-load, always on the curve. Zero net thrust needs a mean of 38.4 rad/s; measured 38.3.
2. **The stance thigh is not the lever.** I assumed ~9.7 rad/s in §43.1; it is 11.4 rad/s and on its power limit. Asking it to turn faster costs torque it does not have.
3. **The stance leg is short.** `v = rim + (h + R) × thigh rate + knee term`. With 7.59 m/s, 11.4 rad/s, a rim of at least 2.6 m/s in stance and a knee term ≥ 0, the lever `h + R` is at most 0.44 m, so `h` is at most ~0.35 m: at or under the default stance (0.354 m), against 0.42 m available inside the calf margin. With a rim of 3.0 m/s it is 0.32 m. This is an inference (mean of |rate|, not a signed stance mean); the stance budget of §43.4 measures it directly.
4. **So the speed is in the leg height.** The same 11.4 rad/s on a 0.40 m leg is +0.5 m/s (≈ 8.1-8.2), on 0.42 m +0.8 m/s (≈ 8.4).
5. **80 % of the leg power is swing** (412 of 514 W), and the knee is at its speed limit in swing (p95 96 %). The cadence cannot rise, and "fold the knee more in swing" (§43.1) is not available: the knee has no speed left. More speed has to come from each stance, not from more strides.
6. **Launch has slack.** In the launch window the wheels are on their curve only 55 % of the time (torque mean 29 %), and the average acceleration is ~1.9 m/s² against a tip-back limit of ~7.7. 100 m at a constant 7.59 m/s is 13.2 s; the run takes 14.82 s. This is 100 m time, not top speed, and is left for a later stage.

### 44.3 With 10 kg: 100 m in 18.10 s, steady 6.08 m/s

| | no payload | 10 kg |
|---|---|---|
| wheel speed, on curve | 85 %, 100 % | **74 %, 82 %** |
| thigh stance speed | 60 % | 50 % |
| calf stance torque mean / p95 | 64 % / 100 % | **78 % / 100 %** |
| calf stance power + / − | +84 / −12 W | +42 / **−91 W** |
| duty | 12 % | 15 % |

- The wheels run at 33 rad/s, far under the 37.7 rad/s balance point, so they push ~40-70 N more than rolling resistance needs. That thrust is being eaten by a drag of the same size: the landings (the knee brakes 91 W per stance leg).
- **The knee is the wall with payload:** 78 % of stall on average through stance.
- A taller stance leg helps here too: the knee's lever arm on the load falls from 0.154 m (default pose) towards 0.10 m (near the stop), about 35 % less knee torque per newton.

### 44.4 Speed5 (`HighSpeedStride3GaitSprint10Speed5`), implemented, not trained

Warm start: Speed3 `model_500`. Built on Speed3's env (the world that produced `model_500`), so only these change:

| group | change | why |
|---|---|---|
| W | `wheel_brake` and `touchdown_rim_match` with `absolute_spin=True` | §43.2. By the weights, `wheel_brake` (−0.02 × ~450 N × ~1.1 m/s × 0.49 wheels down ≈ −5) was about a third of the `sprint_speed` pay (3 × 4.6 ≈ 14) and grew with every rad/s of leg rotation. Check the real size in the Speed3 log |
| H | new `stance_leg_height` (+4.0): hip-to-axle height of grounded legs that sweep back faster than 1 m/s, 0 at 0.32 m to full at 0.40 m, gated on the command | §44.2 points 3-4. Inert if the stance is already that tall |
| E | `speed_envelope_ratio`, start 7.8, +0.2 per 100 iterations, `ratio_up` 0.84, max 9.0 | Speed3 never trained a command above 7.8; Speed4's 0.80 kept the stick 0.8 m/s above the robot. Speed3 read ~0.85 at its 7.8 top, so 0.84 lets the stick rise only as the robot follows |
| S | `airborne_share_excess` removed | never flattened the stride (§39.1), as in Speed4 |
| T | slopes and stairs removed: flat 0.78, random rough 0.14, obstacles 0.08 | §40.1 |

Unchanged: network, observations, kp / kd, motor constants, the 90 % reserve, Speed3's payload (5-11 kg on 70 %, COM ×0.6), pushes, latency, friction, every other reward. Details: CHANGES §35.

Not changed on purpose:

- **Default pose.** The tall default pose stalled in Sprint9 and conflicts with the `INIT_STATE` start. The reward only asks for height in stance, at speed.
- **Calf stop.** `h1` 0.40 m is ~0.2 rad short of the stop; the CaT calf margin stays.
- **Landing position, knee push-off.** Not measured yet (they need the stance budget).

Expected: 8.1-8.4 m/s held if the stance leg goes from ≤ 0.35 m to 0.40-0.42 m at the present thigh rate. This is a paper number. 8.4+ also needs the rim speed kept in stance or some knee push-off.

### 44.5 What to watch, and when to stop

| signal | meaning |
|---|---|
| `Episode_Reward/wheel_brake`, `touchdown_rim_match` at iteration 0-20 against Speed3's values | the size of the old mis-charge |
| `Episode_Reward/stance_leg_height` at the start | near its maximum from iteration 0: the stance is already tall, point 3 of §44.2 is wrong, the lever is elsewhere. Stop and read the stance budget |
| `Episode_Reward/stance_leg_height` rising | the lever is being used |
| `envelope_hi`, `envelope_ratio` | the stick should step up only when the ratio is ≥ 0.84. If it never leaves 7.8 while the stand-in improves, lower to 0.82 |
| CaT calf terminations, `calf_end_stop` | rising: the taller leg is hitting the margin; lower `h1` to 0.38 |
| every 100 iterations | stand-in slam at 8.5, `motor_usage --v 8 --payload 10`, `stride_diag --vmax 8 --only dash` (stance budget) |

### 44.6 Commands (cluster, `~/rith-hsl`, env `dhav`)

```bash
git pull
python -m pytest tests/test_sprint10.py -q           # must pass before training: a config error breaks every task

# stance budget of S3 500 (the two runs that failed), ~5 min
M=logs/him_rsl_rl/mjlab/dhav1w/highspeed_stride3_gait_sprint10_speed3/phase3/2026-11-15_04-10-15/model_500_jit.pt
python scripts/stride_diag_dhav1w.py --policy $M --label s3_500_v8 --vmax 8 --only dash
sed -n '/Stance speed budget/,/^## /p' analysis/stride_diag/s3_500_v8/diag.md

# Speed5
CUDA_VISIBLE_DEVICES=2 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Speed5-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint10_speed5 \
  --logger tensorboard --device cuda:0 --headless --num_envs 8192 \
  --warm_start ~/best/s3_model_500.pt 2>&1 | tee logs/console/speed5.log
```

If the budget shows a hip-to-axle height of 0.40 m or more, do not start Speed5 as it is: the height reward would do nothing, and the budget's short term decides instead.

## 45. Speed5 results: no speed gain; the stance speed budget explains the 7.6 m/s plateau (16 Nov)

Run: `highspeed_stride3_gait_sprint10_speed5/phase3/2026-11-15_15-25-06`, warm start Speed3 `model_500`, 1500 iterations, 8192 envs. Config checked in `params/env.yaml` (`stance_leg_height`, `absolute_spin` present; `airborne_share_excess` gone).

Note: the training console log (`logs/console/speed5.log`) printed only `wheel_brake` of the three terms grepped. Read rewards from the TensorBoard events, not the console log.

### 45.1 Flat 100 m from standing (`motor_usage_dhav1w.py --v 8.5 9`, every checkpoint)

| it | 100 m at 8.5 / 9 cmd | steady vx at 8.5 / 9 | P− | no wheel down |
|---|---|---|---|---|
| 0 (= S3 500) | 14.78 / 14.80 s | 7.62 / 7.61 | −347 W | 59 % |
| 100 | 15.34 / 15.38 | 7.28 / 7.27 | −335 | 56 % |
| 200 | 15.04 / 15.02 | 7.52 / 7.52 | −346 | 57 % |
| 300 | 15.30 / 15.28 | 7.26 / 7.25 | −332 | 55 % |
| 400 | 15.16 / 15.14 | 7.36 / 7.34 | −345 | 58 % |
| **500** | **14.70 / 14.66** | **7.66 / 7.66** | −360 | 61 % |
| 600 | 15.06 / 15.06 | 7.37 / 7.37 | −336 | 58 % |
| 700 | 14.96 / 14.94 | 7.44 / 7.46 | −351 | 58 % |
| 800 | 15.38 / 15.20 | 7.46 / 7.54 | −475 | 64 % |
| 900 | 14.88 / 14.86 | 7.58 / 7.63 | −429 | 68 % |
| **1000** | 14.74 / **14.68** | 7.61 / **7.68** | −436 | 64 % |
| 1100 | 14.98 / 14.94 | 7.58 / 7.57 | −442 | 62 % |
| 1200 | 15.30 / 15.26 | 7.39 / 7.44 | −458 | 60 % |
| 1300 | 15.14 / 15.10 | 7.55 / 7.51 | −416 | 61 % |
| 1400 | 15.10 / 15.08 | 7.52 / 7.58 | −494 | 64 % |
| 1499 | 15.04 / 14.90 | 7.58 / 7.63 | −454 | 61 % |

- **No speed gain.** Every checkpoint holds 7.25-7.68 m/s; the best (500: 7.66, 14.70 s; 1000: 7.68 at a 9 command) equals the donor (7.62, 14.78 s) within run-to-run spread.
- Commands 8.5 and 9 give the same speed: the policy saturates at its own top speed, not at the stick.
- **Braking power rose ~30 % from iteration 800** (−347 → −430 to −494 W) and the airborne share went 59 → 61-68 %. P+ stayed ~850 W, CoT 0.50.

### 45.2 Training signals (TensorBoard)

| iteration | 0 | 10 | 50 | 100 | 300 | 600 | 1000 | 1499 |
|---|---|---|---|---|---|---|---|---|
| `stance_leg_height` | 0.001 | 0.101 | 0.350 | 0.513 | 0.348 | 0.443 | 0.517 | 0.521 |
| `touchdown_rim_match` | −0.002 | −0.088 | −0.485 | −0.541 | −0.621 | −0.599 | −0.532 | −0.507 |
| `wheel_brake` | 0 | −0.046 | −0.155 | −0.181 | −0.215 | −0.288 | −0.273 | −0.284 |
| `sprint_speed` | 0 | 0.52 | 2.87 | 3.17 | 2.89 | 3.08 | 2.98 | 3.10 |
| `envelope_hi` | 7.8 | 7.8 | 7.8 | 8.0 | 8.0 | 8.0 | 8.0 | 8.0 |
| `envelope_ratio` | 0.09 | 0.88 | 0.90 | 0.86 | 0.81 | 0.80 | 0.83 | 0.81 |

- `stance_leg_height` / `sprint_speed` stays at 0.12-0.19 from iteration 10: the height reward was mostly paid from the start (the stance leg was already 0.37 m, `q` ≈ 0.6) and its remaining gradient (0.37 → 0.40 m) was weak.
- The envelope stepped once (7.8 → 8.0 at ~100) and then held: the ratio fell to 0.80-0.83, under the 0.84 gate. No command above 8.0 was trained.
- `wheel_brake` and `touchdown_rim_match` (absolute spin) are −0.3 and −0.5 against `sprint_speed` +3: small.

### 45.3 Stance speed budget (`stride_diag --vmax 8 --only dash`), donor vs final

Exact per sample: `vx = wheel motor (joint speed × R) + carry (leg rotation × R) + stroke (hub swept back) + slip`. The leg's part (carry + stroke) is split as thigh term `(h + R) × thigh rate` + knee term `(h_knee + R) × calf rate` + a residual, which is the base's pitch rate × (h + R) (positive pitch rate = nose down = helps the sweep).

| | S3 500 (it 0) | S5 1499 | S3 500, 10 kg | S5 1499, 10 kg |
|---|---|---|---|---|
| vx in stance | 7.70 | 7.63 | 6.16 | 5.94 |
| wheel motor | 2.63 | **2.30** | 2.46 | **1.97** |
| carry | 1.17 | 1.17 | 0.72 | 0.77 |
| stroke | 4.22 | **4.38** | 3.20 | 3.38 |
| slip | −0.33 | −0.22 | −0.22 | −0.18 |
| thigh rate (rad/s) | 11.1 | 11.2 | 9.7 | 9.9 |
| calf rate (rad/s, + = extending) | 4.6 | 4.3 | 0.1 | 0.3 |
| hip-to-axle height | 0.370 m | **0.380 m** | 0.382 | 0.387 |
| thigh term | 5.08 | 5.22 | 4.54 | 4.71 |
| knee term | 1.36 | 1.26 | 0.05 | 0.11 |
| **pitch residual** (carry + stroke − thigh − knee) | **−1.05** | **−0.93** | −0.67 | −0.67 |
| wheel joint speed TD / LO (rad/s) | 39.5 / 29.8 | **30.2 / 25.8** | 36.2 / 25.8 | **23.5 / 21.2** |
| axle x from hip TD / LO | +0.023 / −0.120 m | +0.020 / −0.121 | +0.055 / −0.077 | +0.057 / −0.095 |
| stance normal force | 243 N | 245 N | 427 N | 437 N |
| gait | gallop, 3.25 strides/s, flight 0.59 | gallop, 3.26/s, flight 0.61 | trot, 3.43/s | trot, 2.95/s |
| roll sd | 2.85 deg | **0.94** | 1.24 | 0.99 |
| gait gate | FAIL (roll sd) | **PASS** | | |

The budget closes to 0.01 m/s on every row.

### 45.4 What the budget shows

**1. Where 7.7 m/s comes from (S3 500):** the hub rolls over the ground at 3.47 m/s (wheel motor 2.63 + carry 1.17 − slip 0.33) and the legs sweep it back under the body at 4.22 m/s. The leg's 5.39 m/s is thigh 5.08 + knee extension 1.36 − **1.05 lost to body pitch**.

**2. Body pitch costs ~1 m/s in stance.** The residual is −1.05 m/s (S3 500) and −0.93 (S5 1499): the base rotates nose-up at ~2.0-2.3 rad/s on average while a wheel is down, which moves the hub forward under the body and cancels a fifth of the leg sweep. This is the largest single loss in the budget and no reward targets it directly (`stance_stroke` pays the net stroke, so the gradient exists but is mixed with everything else). Per-wheel numbers (front vs rear) are in `diag.json` and not read yet.

**3. The wheel drains in every stance, and that is rolling resistance.** S3 500: 39.5 rad/s at touchdown → 29.8 at lift-off. A one-wheel-at-a-time gallop at 3.25 strides/s gives 13 stances per second, each carrying `m g / 13` = 17.3 N·s of normal impulse. Rolling resistance (0.01 m) takes `0.01 × 17.3` = 0.173 N·m·s from the wheel (wheel + armature inertia 0.0112 kg·m²: −15.4 rad/s). The motor adds ~1.7 N·m net at ~35 rad/s for the 37 ms stance (+5.7 rad/s). Net −9.7 rad/s: **exactly the measured drop.** So:
   - total rolling drag is fixed (`0.01 m g / R` = 26 N) whatever the gait;
   - but the drop per stance shrinks with longer stances (the motor gets more time): duty 0.12 → 0.24 would roughly halve it (wheel motor term ~+0.25 m/s).

**4. The corrected touchdown term made the wheels land slow.** S5 1499 lands its wheel at 30.2 rad/s instead of 39.5 (10 kg: 23.5 instead of 36.2). With the leg already sweeping at ~15 rad/s, a wheel at 39.5 has an absolute rim speed of ~4.7 m/s against ~3.5 m/s of ground speed: `touchdown_rim_match` with `absolute_spin` charges that 1.2 m/s, so the policy slowed the wheel before landing. But a rim **faster** than the ground is not braking: it is the wheel spending its stored spin as forward thrust. The old joint-speed version (S3 500) happened to read that landing as matched (3.4 vs 3.5 m/s) and kept the wheel fast. The term is symmetric and should charge only a rim slower than the ground (as `wheel_brake` does).
   - Effect: wheel motor term −0.33 m/s, partly offset by less slip (+0.11).

**5. The height reward worked, a little.** Hip-to-axle height 0.370 → 0.380 m (+1 cm), thigh term +0.14 m/s at the same thigh rate. The inference in §44.2 (stance leg ≤ 0.35 m) was wrong: it is 0.37 m. The lever is real but smaller: 0.38 → 0.41 m is worth ~+0.3 m/s.

**6. Net:** stroke +0.16 (height) and slip +0.11 against wheel motor −0.33: 7.70 → 7.63. That is why 1500 iterations changed nothing.

**7. With 10 kg the knee stops pushing** (calf rate 0.1-0.3 rad/s in stance, knee term ~0) and the stance normal force is 430 N. S5 1499 lost 0.22 m/s here (6.16 → 5.94), mostly from the slow landing wheel (23.5 rad/s).

### 45.5 What was good

| what | evidence |
|---|---|
| Stability at the same speed | roll sd at 8 m/s 2.85 → **0.94 deg**, max tilt 7.95 → 4.40, **gait gate PASS** (first time on this line), diagonal correlation 0.23 → 0.29 |
| Nothing broke | every checkpoint ran 100 m clean at 8.5 and 9; no falls, no self-contact, calf never past its stop |
| The new tools | the stance budget closes to 0.01 m/s and showed where every m/s comes from; the wheel-drain arithmetic matches the measurement exactly |
| The bug fix itself | slip after the fix is small (−0.2 to −0.3 m/s) and of the opposite sign to the old "skid" (+0.85-0.96): the stance wheels were never braking |
| Height reward | +1 cm of stance leg, +0.14 m/s of thigh term |

### 45.6 What was bad

| what | why |
|---|---|
| No speed gain (7.62 → 7.25-7.68) | the height lever was mostly used already; the corrected touchdown term cost as much as the height gave |
| Landing wheel speed 39.5 → 30.2 rad/s (10 kg: 36.2 → 23.5) | symmetric `touchdown_rim_match` with absolute spin charges a fast rim, which is thrust, not skid |
| 10 kg speed 6.16 → 5.94 | same cause |
| Braking power +30 % after iteration 800, airborne share up to 68 % | harder landings with no speed for it |
| Envelope stuck at 8.0 | ratio 0.80-0.83 under the 0.84 gate. Not the limit here: speed is the same at 8.5 and 9 |
| My two inferences | §44.2's ≤ 0.35 m stance leg (it is 0.37); and the guess, from the reward ratio, that it was ~0.40 m. The measurement should have come before the run (§44.6 said so; the `~/best/` path failed and the run started without it) |

### 45.7 Where 8.4 m/s can come from now (paper numbers from the budget)

| lever | from the budget | estimate |
|---|---|---|
| Body pitch in stance | −0.93 to −1.05 m/s lost | **+0.3 to +0.5** if halved. Largest; needs the front / rear split first |
| Landing wheel spin back to ~39.5 rad/s | wheel motor 2.30 → 2.63 | +0.2 to +0.3 (one-sided `touchdown_rim_match`) |
| Taller stance leg 0.38 → 0.41 m | 11.2 rad/s × 3 cm | +0.3 (move `h0` / `h1` to 0.36 / 0.42) |
| Longer stance (duty 0.12 → ~0.2) | wheel drain −9.7 rad/s per stance | +0.2 to +0.3, but needs a longer stroke (0.14 → ~0.25 m) |
| Thigh rate | 11.2 rad/s, on its power limit | ~0 |
| Knee extension | already +1.3 m/s, torque p95 100 % | ~0 |

On paper +1.0 to +1.4 m/s → 8.6-9.0, consistent with §43.1. The first two rows are the cheapest.

### 45.8 Next

1. **Per-wheel budget** (front vs rear pitch loss, landing wheel speed), from the existing `diag.json`:

   ```bash
   for N in 0 1499; do python - <<EOF
   import json; d = json.load(open("analysis/stride_diag/s5_${N}_v8/diag.json"))["dash"]["gait"]["wheels"]
   print("== $N  wheel   vx  motor carry stroke  slip thigh knee pitch  h     TD    LO   xTD    xLO")
   for w, v in d.items():
       p = v["carry_stance"] + v["stroke_stance_mean"] - v["thigh_term_stance"] - v["knee_term_stance"]
       print(f"   {w:<5}{v['vx_stance']:6.2f}{v['rim_speed_stance']:6.2f}{v['carry_stance']:6.2f}{v['stroke_stance_mean']:6.2f}"
             f"{v['stance_long_slip_signed']:6.2f}{v['thigh_term_stance']:6.2f}{v['knee_term_stance']:5.2f}{p:6.2f}"
             f"{v['hip_axle_h_stance']:6.3f}{v['wheel_joint_speed_td']:6.1f}{v['wheel_joint_speed_lo']:6.1f}"
             f"{v['hip_x_td']:7.3f}{v['hip_x_lo']:7.3f}")
   EOF
   done
   ```

2. Next run (Speed6), from S5 1499 (the steadiest) or S3 500 (the fastest landing wheel):
   - `touchdown_rim_match`: one-sided (charge only a rim slower than the ground);
   - a stance pitch-rate term chosen from the per-wheel split;
   - `stance_leg_height` `h0` / `h1` 0.36 / 0.42.
3. Robustness tests (stand-in, Manit 70) on S5 500 / 1000 / 1499, since 1499 is the steadiest checkpoint so far at the same speed.

## 46. Per-wheel stance budget, where the speed can come from, and whether 8.5+ is reachable (16 Nov)

### 46.1 Per-wheel stance budget (`diag.json` of §45.3, 8 m/s dash)

| per wheel, in stance | front S3 500 | front S5 1499 | rear S3 500 | rear S5 1499 |
|---|---|---|---|---|
| body vx while this wheel is down | 7.63 | 7.55 | 7.77 | 7.72 |
| wheel motor | 2.76 | **2.09** | 2.50 | 2.51 |
| carry | 1.14 | 1.22 | 1.20 | 1.12 |
| stroke | 4.20 | 4.55 | 4.23 | 4.21 |
| slip | −0.48 | −0.31 | −0.17 | −0.12 |
| thigh term (rate = term / (h + R)) | 6.0 (**13.0 rad/s**, 68 % of no-load) | 5.85 (12.6) | 4.15 (**9.2 rad/s**, 48 %) | 4.59 (10.0) |
| knee term | 1.02 | 1.27 | 1.71 | 1.23 |
| **pitch residual** | **−1.69** | **−1.35** | −0.43 | −0.49 |
| hip-to-axle height | 0.377 | 0.388 | 0.363 | 0.372 |
| wheel joint speed TD / LO | 39.4 / 30.8 | **22.4 / 24.2** | 39.5 / 28.9 | 38.0 / 27.5 |
| axle x from the hip, TD / LO | **+0.075** / −0.079 | +0.058 / −0.097 | −0.028 / −0.162 | −0.018 / −0.144 |

(Left and right of each pair agree to 0.06 m/s; the table shows their mean.)

### 46.2 Reading

1. **The pitch loss is a front-stance loss.** Front −1.7 m/s, rear −0.4 (S3 500). While a front wheel is down the base turns nose-up at ~3.7 rad/s (1.7 / 0.46 m). Two moments do it: the front wheel's normal force acts 0.30-0.33 m ahead of the COM (front hip 0.25 m ahead of the COM, plus the 7.5 cm the wheel lands ahead of its hip); and the forward traction of the over-spinning front wheel (slip −0.48) acts below the COM.
2. **Landing ahead of the hip fights the front thigh.** A normal force on a wheel 6-7 cm ahead of the hip turns the leg forward, against the sweep (~15-18 N·m at an assumed ~250 N; the per-wheel force is not in the table). At 13 rad/s the thigh has 40 × (1 − 13/19) ≈ 12.7 N·m left. The front thigh is power-limited partly because it holds the leg against its own landing load. The rear lands behind its hip, where the load turns the leg backward (with the sweep): the rear thigh needs only 9-10 rad/s and has speed to spare.
3. **S5 moved the front in the right direction.** Front touchdown 7.5 → 5.8 cm ahead of the hip, front pitch loss −1.69 → −1.35 (+0.34 m/s), knee term +0.25, slip +0.17.
4. **The slow landing wheel is front only.** Front wheels land at 22 rad/s (S3 500: 39), rear at 38 (39.5). The symmetric absolute-spin `touchdown_rim_match` (§45.4 point 4) bit on the front, where the leg sweeps fastest at touchdown. On front stances the wheel motor term fell 0.67 m/s; the pitch / knee / slip gains (+0.76) covered it, so front-stance speed fell only 0.08.
5. **The budget terms trade off; they are not independent knobs.** Body speed is a state set by momentum, and the kinematic terms rearrange to match it (point 4). The wheels are not short of thrust either: at 30 rad/s each wheel motor still has ~3.4 N·m (>100 N of thrust for four) against ~26 N of rolling drag; they sit at 85 % of no-load only because little thrust is needed. **The binding limit is kinematic: how fast the stance leg can sweep the hub back while the wheel is down** (thigh power, its landing load, body pitch, leg height, a 37 ms stance). The "+1.0-1.4 m/s" of §45.7 is an upper bound; the gains below are partly additive.

### 46.3 Where the speed can come from (official constants, this gait family)

| lever | mechanism | estimate |
|---|---|---|
| One-sided `touchdown_rim_match` | front wheels land at ~39 rad/s again and S5's front gains stay | +0.2-0.3 |
| Front wheel lands at the hip (+5.8 → ~+2 cm) | smaller nose-up moment; the landing load stops opposing the front thigh. The first 1.7 cm gave +0.34 m/s on front stances | +0.2-0.4 |
| Rear thigh sweep 10 → 12-13 rad/s | rear has torque to spare (load behind the hip) | +0.1-0.3 |
| Stance leg 0.37-0.39 → 0.41 m | longer lever at the same thigh rate | +0.2-0.3 |
| Longer stance (duty 0.12 → ~0.2) | halves the wheel drain per stance (§45.4 point 3) | +0.1-0.3, needs a longer stroke |

Together, not fully additive: **+0.5 to +1.0 m/s → 8.1-8.6 m/s held.**

### 46.4 Is 8.5+ reachable with this architecture?

- **The network is not what limits the speed.** The actor already runs a 3.25 strides/s gallop with clean contacts, 0 falls and roll sd 0.94 deg at 7.6 m/s. Every measured limit is in the plant: thigh power, the front landing moment, wheel drain, leg height. A bigger or recurrent network would not move any of them.
- **What does constrain it, and is fixed by the rules or by us:**
  - 50 Hz policy rate with 37 ms stances: fewer than two actions per stance, so touchdown placement and timing are decided a step ahead (fixed by the rules);
  - kp 40 / kd 1.0: a soft leg PD for a 37 ms stance (judge allows changes; our own rule and hardware risk keep it);
  - the default pose (allowed; conflicts with the `INIT_STATE` start);
  - the gait basin: every run since stride3 has been a warm start of the same gait.
- **Verdict:** 8.1-8.4 m/s held is a realistic target for the next one or two runs. 8.5+ held is at the edge of this gait family under the official constants (the §43 paper ceiling is ~8.5-9.0). Reaching it probably needs the front-landing change to work fully, plus one of: a taller default pose, a longer stance (different gait), or stiffer leg PD.
- **The leaderboard number may not be held speed.** The proxy (and presumably xTerra's harness) reports `top_speed_1s`, the best 1 s moving average of a dash at the `deploy.yaml` forward limit. Our 7.6 is the steady mean, and the body speed swings by ~0.2 m/s within a stride (front 7.55 vs rear 7.72 in stance). Measure `top_speed_1s` on S5 1499 before comparing with 8.43.

### 46.5 What the leaderboard leader may be doing differently (guesses; nothing is known)

| possibility | how likely, and why |
|---|---|
| Edited actuator values in `deploy.yaml` (the leaderboard reads them) | possible (§32); the final evaluation uses the official constants (§33), so such a number would not survive |
| Higher leg kp, different default pose | allowed by the judge, and both raise the sweep / placement ceiling; we kept them fixed |
| A different gait (more wheels down, longer stance, a skating or bounding pattern) | plausible: our line has been one warm-started gait since stride3 |
| A different training recipe (from scratch on a speed objective, a teacher-student with privileged state, longer training) | plausible; it changes the gait found, not the network's capacity |
| A different actor network | least likely to be the cause on its own: the limits we measure are mechanical |

### 46.6 Decision for Speed6

- **Warm start S5 1499.** It is steadier (roll sd 0.94, gait gate PASS), already lands its front wheels 1.7 cm further back with 0.34 m/s less front pitch loss, and its knee pushes more. Its one bad habit, the slow front wheel at touchdown, is a single action dimension driven by one reward term: removing the term's overspin charge should undo it within a few hundred iterations. The front-landing posture of S3 500 would be the harder thing to retrain.
- Changes, one-at-a-time on the S5 env:
  - one-sided `touchdown_rim_match`;
  - a front-landing term (front axle x at touchdown relative to the hip, target ≤ +0.02 m);
  - a rear sweep term;
  - `stance_leg_height` 0.36 / 0.42.
- **Before training:** the leaderboard proxy on S5 1499 (`top_speed_1s` at an 8.5 limit) and the robustness tests (stand-in, Manit 70).

## 47. Speed6 (`HighSpeedStride3GaitSprint10Speed6`): fix the front stance (implemented 16 Nov, not trained)

Warm start: Speed5 `model_1499` (§46.6). Built on the Speed5 env. Every change aims at one measured loss in the per-wheel budget (§46.1-46.3):

| group | change | measured loss it targets | expected |
|---|---|---|---|
| F1 | `touchdown_rim_match`: `one_sided=True` (charge only `v_axle − rim > 0`, the braking skid); weight −3.0 and absolute spin kept | S5 front wheels land at 22 rad/s (39 before): −0.67 m/s of wheel speed per front stance | front TD speed back to ~38-39 rad/s; +0.2-0.3 |
| F2 | new `front_touchdown_ahead` (−5.0): front axle ahead of its hip at touchdown beyond +2 cm, per 5 cm, clamped at 2; the policy-step reading is moved back to the touchdown instant by `stroke × contact time` | front lands +5.8 cm ahead (rear −1.8): nose-up moment and a load that turns the front leg forward | front TD → ≤ +2 cm; +0.2-0.4 |
| F3 | new `front_stance_pitch_up` (−0.5): nose-up base pitch rate while a front wheel is down | front-stance pitch residual −1.35 m/s | together with F2 |
| H1 | `stance_leg_height` ramp 0.32-0.40 → 0.36-0.41 m | stance leg 0.37-0.39 m; old ramp already ~70 % paid | +0.1-0.3 |
| E1 | envelope start 8.0, `ratio_up` 0.84 → 0.80 | Speed5 froze at 8.0; no command above 8 trained | lets the stick reach 8.4-9.0 |

Sizes: F2 at the present +5.8 cm costs ~0.5 per second of dash (−5 × 0.76 per front touchdown × 6.5 front touchdowns/s × 0.02 s), the same order as `touchdown_rim_match` in Speed5 (−0.5); F3 at ~3 rad/s for ~24 % of the time ≈ −0.4. Both stay well under `sprint_speed` (+3).

Not added, on purpose:

- **A rear-sweep term.** The rear thigh has speed to spare, but body speed is shared by all legs. A faster rear sweep alone only trades against the rear wheel's speed (§46.2 point 5).
- **kp, default pose, calf limits, network:** unchanged.

Target: 8.1-8.4 m/s held. Speed6 is right if the per-wheel budget shows the front touchdown at ≤ +3 cm, the front wheel at touchdown ≥ 36 rad/s and the front pitch residual ≥ −0.8 m/s.

What to watch in TensorBoard (not the console log):

| signal | meaning |
|---|---|
| `front_touchdown_ahead` falling towards 0 | the front lands at the hip |
| `front_stance_pitch_up` falling | less nose-up rotation in front stance |
| `touchdown_rim_match` | should drop below Speed5's −0.5 at once (overspin is free now) |
| `envelope_hi` stepping past 8.0 | commands above 8 are trained |
| `stance_leg_height`, CaT calf terminations | the leg gets taller without hitting the calf margin |
| `sprint_speed` | must not fall below ~3.0 |

Stop and inspect if the airborne share or braking power climbs and held speed falls. That would mean the front legs are unloading: landing far back and carrying less weight, so the rear does all the work.

Per checkpoint: `motor_usage --v 8.5` sweep, then `stride_diag --vmax 8 --only dash` with the per-wheel table of §45.8 on the best two, then the leaderboard proxy (`top_speed_1s`) and Manit 70.

## 48. Speed6 results: +0.15 m/s, fastest checkpoint so far; gate fails on a curb (16 Nov)

Run: `highspeed_stride3_gait_sprint10_speed6/phase3/2026-11-15_18-48-29`, warm start S5 `model_1499`, 1500 iterations. Changes: §47.

### 48.1 Flat 100 m from standing, 8.5 command (`motor_usage_dhav1w.py`, every checkpoint)

| checkpoint | 100 m | steady vx | P+ / P− | no wheel down |
|---|---|---|---|---|
| S5 1499 (warm start) | 15.04 s | 7.58 | 850 / −454 W | 61 % |
| S6 0 | 15.04 | 7.52 | 873 / −481 | 63 % |
| S6 100 | 15.18 | 7.43 | 870 / −479 | 61 % |
| S6 200 | 14.88 | 7.63 | 843 / −425 | 62 % |
| S6 300 | 15.02 | 7.56 | 887 / −468 | 61 % |
| S6 400 | 15.58 | 7.22 | 855 / −492 | 68 % |
| S6 500 | 14.96 | 7.67 | 843 / −434 | 63 % |
| S6 600 | 14.96 | 7.64 | 826 / −393 | 63 % |
| S6 700 | 14.86 | 7.69 | 844 / −406 | 61 % |
| S6 800 | 14.82 | 7.73 | 845 / −402 | 60 % |
| S6 900 | 14.80 | 7.64 | 866 / −412 | 56 % |
| **S6 1000** | **14.60** | **7.76** | 865 / −400 | 56 % |
| **S6 1100** | **14.58** | 7.74 | 832 / −381 | 58 % |
| S6 1200 | 14.74 | 7.71 | 855 / −411 | 58 % |
| S6 1300 | 15.06 | 7.67 | 847 / −413 | 62 % |
| S6 1400 | 14.90 | 7.65 | 821 / −368 | 61 % |
| S6 1499 | 14.80 | 7.61 | 835 / −411 | 66 % |

- Best: **S6 1000 (14.60 s, 7.76 m/s)** and S6 1100 (14.58 s, 7.74). The fastest checkpoints of the Speed line (previous best: S5 500, 14.70 s, 7.66).
- **The gain is a trend, not one checkpoint:** iterations 800-1200 all hold 7.71-7.76. After 1200 the speed falls back to 7.61-7.67.
- Braking power −454 → −368 to −411 W; CoT 0.50 → 0.48-0.49.
- **P+ stays at 820-890 W on every checkpoint since Speed3**, whatever the speed: the leg motors work at a fixed power budget.

### 48.2 Per-wheel stance budget (`stride_diag --vmax 8 --only dash`)

Front wheels (FL / FR, mean):

| | S5 1499 | S6 800 | S6 1000 | S6 1100 | target (§47) |
|---|---|---|---|---|---|
| wheel joint speed at touchdown | 22.4 | 32.5 | **35.7** | 34.8 | ≥ 36 |
| wheel motor | 2.09 | 2.40 | 2.45 | 2.52 | |
| axle x from the hip at touchdown | +0.058 | +0.045 | **+0.041** | +0.044 | ≤ +0.03 |
| **pitch residual** | **−1.35** | −1.30 | **−1.30** | −1.35 | ≥ −0.8 |
| thigh term | 5.85 | 5.44 | 5.43 | 5.31 | |
| knee term | 1.27 | 1.50 | 1.50 | 1.45 | |
| slip | −0.31 | −0.35 | −0.39 | −0.35 | |
| hip-to-axle height | 0.388 | 0.386 | 0.381 | 0.385 | |
| body vx in front stance | 7.55 | 7.68 | 7.68 | 7.58 | |

Rear wheels (RL / RR, mean):

| | S5 1499 | S6 1000 |
|---|---|---|
| wheel joint speed at touchdown | 38.0 | **39.7** |
| wheel motor | 2.51 | 2.68 |
| pitch residual | −0.48 | −0.37 |
| hip-to-axle height | 0.372 | 0.376 |
| body vx in rear stance | 7.72 | **7.88** |

Gait: roll sd 0.94 (S5 1499) → 1.21-1.26 deg. All three S6 checkpoints **fail the gait gate on roll sd only** (limit 1.2). Flight share 0.56-0.61.

### 48.3 Leaderboard proxy, S6 1000 (`--vmax 8.5 --mc 8`)

| | S5 1499 | **S6 1000** |
|---|---|---|
| top speed (best 1 s) | 7.64 m/s | **7.81 m/s** |
| 100 m | 15.0 s | **14.6 s** |
| nominal ladder: reaches / tracks to | 7.61 / 8.5 | **7.78** / 8.5 |
| field ladder (mu 0.6, rolling 0.02, motors ×0.9, 10 ms): reaches / tracks to | 6.43 / 7.0 | **6.63** / 7.0 |
| series (randomised 100 m dashes) | 11/12, P(fall) 0.08 | **12/12, P(fall) 0.00** |
| gate | FAIL 56/57: `terrain_blocks_v1.5` fall | FAIL 56/57: **`terrain_curbs_v1`: cleared 5 of 6 curbs** |
| clean to (nominal / field) | 3.5 / 0.0 | 3.0 / 2.5 |
| sim score (our proxy) | 0.0 | 0.0 |

- S6 1000 passes the blocks case that S5 1499 fell on, and has no fall anywhere.
- It fails the curb course at 1 m/s: the base stopped 0.4 m past one curb instead of clearing all six (a stall, not a fall). One gate failure sets our proxy's sim score to 0 whatever the speed.

### 48.4 What worked

| what | evidence |
|---|---|
| One-sided `touchdown_rim_match` | front wheels land at 35.7 rad/s (S5: 22.4), rear 39.7 (38.0); wheel motor term +0.36 m/s front, +0.17 rear |
| Speed | best 1 s 7.64 → **7.81 m/s**; held 7.58 → 7.76; 100 m 15.04 → **14.58-14.60 s**: best of the Speed line |
| Field world | 6.43 → 6.63 m/s |
| Reliability of the dash | series 12/12, no fall; blocks pass |
| Efficiency | braking power −454 → −400 W, CoT 0.48-0.49 |
| Front landing, partly | +5.8 → +4.1 cm ahead of the hip |

### 48.5 What failed

| what | evidence | why (best reading) |
|---|---|---|
| Front pitch loss | −1.35 → −1.30 m/s, unchanged | Landing 1.7 cm further back did not reduce it (this contradicts §46.2 point 3). Either the faster front wheels' extra traction (slip −0.31 → −0.39, a forward force below the COM) tips the nose up as much as the landing change saved, or the nose-up is the gallop's pitch cycle: the front stances must cancel the rear stances' nose-down impulse. Reward shaping cannot remove the second |
| `front_stance_pitch_up` | logged −0.05, ten times under the estimate | too weak to steer anything |
| Front landing target | +4.1 cm against ≤ +3 | −5 too weak, or held by the gait |
| Leg height | 0.38 m, unchanged | the 0.36-0.41 ramp added nothing |
| Trade-off again | front thigh term 5.85 → 5.43 as the front wheel term rose | the budget terms rearrange around the body speed (§46.2 point 5) |
| Roll steadiness | 0.94 → 1.22 deg; gait gate FAIL | |
| Gate | `terrain_curbs_v1`: 5 of 6 curbs at 1 m/s | low-speed curb climbing is barely trained in the Speed line (obstacles 8 %, at speed) |

### 48.6 How far from 8.5+

| measure | now (S6 1000) | gap to 8.5 | gap to the leader (8.43) |
|---|---|---|---|
| best 1 s (the leaderboard measure, our proxy) | 7.81 | **0.69 m/s (−8 %)** | 0.62 |
| held (steady mean) | 7.76 | 0.74 | |
| field world | 6.63 | 1.87 | |

- Our proxy read ~3 % above the real leaderboard when last checked (Soumil 7299: 3.80 vs 3.7). If that still holds, the leaderboard would show ~7.6 and the real gap to 8.43 is ~0.8.
- **Rate of progress:** Speed3 → Speed6 took the held speed 7.61 → 7.76: **~+0.1 m/s per run.** Every lever that moved was partly given back by another term. Total leg power has stayed at 820-890 W since Speed3: the gait is bounded by the legs' power (thigh at its torque limit in swing, at peak power in stance; calf near its speed limit in swing).
- **Verdict:** 8.5 is not reachable by more reward shaping of this gait in the time left. The remaining routes are structural, and all need a team decision because none is tested on hardware:
  - leg kp 40 → ~60 (judge item 4): faster tracking within the 37 ms stance and in swing;
  - a taller default pose (judge item 3): longer lever and stroke; conflicts with the `INIT_STATE` start, and stalled in Sprint9;
  - a different gait (longer stance, less flight).

  Each is uncertain; none is a guaranteed +0.7.
- **Where the points are:** the gate (one stall or fall zeroes the proxy's sim score), yaw at speed, field-world speed and the calf stop. They decide the sim gate and the 60 % hardware run more than +0.3 m/s of nominal speed does.

### 48.7 Next

1. **Speed candidate: S6 1000** (S6 1100 close).
2. Check whether the curb stall is systematic: `--only terrain_curbs terrain_blocks terrain_rough --mc 0 --series 0` on S6 800 / 1000 / 1100 / 1200.
3. Robustness run from S6 1000 (keep the Speed6 rewards):
   - low-speed curbs and blocks with yaw;
   - yaw at 6-7.5 m/s;
   - field-world DR (rolling 0.02, motors ×0.9);
   - calf margin.
4. Optional speed probe, in parallel on another GPU, as a declared ablation: thigh / calf kp 60.

## 49. Robust7.7: make S6 1000 robust without losing its speed (implemented 16 Nov, not trained)

### 49.1 Why

The problem statement scores the real 100 m on a football field at 60 %, and the robot runs only after the sim safety gate passes. So, in order: pass the gate, don't fall on grass, then speed. S6 1000 (7.76 m/s held, best 1 s 7.81) fails the proxy gate on `terrain_curbs_v1` (a stall at 1 m/s), and the Speed line trained a world milder than the hidden-gate stand-in on every axis:

| axis | Speed6 training | stand-in / problem statement |
|---|---|---|
| push | 50-150 N | 250 N × 0.1 s at any speed |
| payload | 5-11 kg, 0.6 of the COM box | 10 / 15 kg at the full ±7 / ±7 / +14 cm corners |
| friction | 0.6-1.2 | 0.4-1.2 (grass 0.4-0.6, rolling 0.015-0.02) |
| motors / latency | ×0.95-1.05 / 0-20 ms | ×0.85-1.10 / 0-40 ms |
| curbs | obstacles only at speed | six 5-10 cm curbs at 1 m/s |
| yaw at top speed | 4-12 % tracked | ±0.5 rad/s steps and slalom |

Hardening the whole world slows the policy (README "too much DR … means slow"; Speed4 lost 0.4-0.6 m/s with 10 kg). Robust7.7 splits the world instead and protects the fast dash explicitly.

### 49.2 What (details: `CHANGES.md` §39)

- **Lanes.** Every env belongs to one lane for the run: speed 40 % (the Speed6 world, unchanged), grass, payload, push, turn (15 % each). Each robustness lane's randomisation moves from the Speed6 range (severity 0) to the stand-in range (severity 1). `robust_lanes` raises a lane's severity by 0.1 per 50-iteration window while its fall share is ≤ 8 % and lowers it above 20 %. Lanes 1-4 also get motors ×0.85-1.10 and latency to 40 ms.
- **Feasible-speed pay.** The reward-side command caps the speed paid in the grass / payload / push lanes (start 6 / 6 / 7 m/s, up to 9), raised while the lane keeps up without falling. The stick is untouched, so the robot still sees a full stick on grass, as on the field, but is not paid to take risks there.
- **Curbs at low speed.** Two pyramid-stair columns (1.0 m treads, 4-12 cm risers), stick capped at 2 m/s, and a `stall` penalty (−2.0).
- **Turn lane.** Dash segments turn inside the yaw envelope (3.5 m/s² / v); yaw tracking pay ×3 there.
- **Teacher anchor** (`rl/anchor_ppo.py`). The warm-start policy is frozen at the first update. Before each PPO update, the actor is pulled toward it with a KL term on the fast flat dash of the speed lane only (observation group `anchor`, ~15-20 % of samples), weight 1.0 → 0.1 over 500 updates. The envelope is measured on the speed lane only.
- Not done: IMU mount tilt / gyro bias (needs a noise-model change in `deploy.yaml`); the stand-in measures it.

### 49.3 Run (cluster, `dhav`)

```bash
S6=<Speed6 run 2026-11-15_18-48-29>/model_1000.pt
python -m pytest tests/test_sprint10_robust.py -q && XT_SLOW=1 python -m pytest tests/test_sprint10_robust.py -q -k cpu
CUDA_VISIBLE_DEVICES=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10Robust-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust --logger tensorboard --device cuda:0 --headless \
  --num_envs 8192 --warm_start $S6 2>&1 | tee logs/console/robust.log
CUDA_VISIBLE_DEVICES=2 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeedStride3GaitSprint10RobustNoAnchor-Dhav1w-Phase3 \
  --experiment_name mjlab/dhav1w_highspeed_stride3_gait_sprint10_robust_noanchor --logger tensorboard --device cuda:0 --headless \
  --num_envs 8192 --warm_start $S6 2>&1 | tee logs/console/robust_noanchor.log
```

Before training: the baseline of S6 1000 on the full stand-in (`hidden_gate_dhav1w.py --policy <S6 1000 _jit.pt> --vmax 7.5 --seeds 3`), the proxy (`leaderboard_eval_dhav1w.py --vmax 8.5 --mc 8`) and the field ladder. The failure list is what each lane should fix.

### 49.4 What to watch (TensorBoard)

| signal | healthy | act if |
|---|---|---|
| `Loss/anchor_kl` | small (< ~0.5) and flat | grows while the speed-lane dash slows: raise `anchor_beta_min` |
| `Loss/anchor_frac` | 0.15-0.25 | ~0: the mask is not firing (stick / lane / column) |
| `Curriculum/robust_lanes/sev/<lane>` | climbs 0 → 1 over ~500-800 iterations | stuck at 0: that lane falls > 8 %; look at its world |
| `Curriculum/robust_lanes/cap/<lane>` | rises from 6-7 | falls to the floor: the lane cannot hold even 6 m/s |
| `Curriculum/speed_envelope/envelope_ratio` | ≥ 0.80, like Speed6 | drops: the speed lane is slowing |
| `Episode_Reward/stall` | → 0 | stays high: curbs too tall for the policy (row levels) |

### 49.5 Per checkpoint (every 100 iterations) and acceptance

1. `motor_usage_dhav1w.py --v 8.5` (100 m and held speed, nominal) — **held ≥ 7.65 m/s, 100 m ≤ 14.8 s**.
2. Proxy `leaderboard_eval_dhav1w.py --vmax 8.5 --mc 8` — **gate 57/57**, field ladder ≥ 6.6 m/s.
3. Stand-in `hidden_gate_dhav1w.py --vmax 7.5 --seeds 10` on the best two — **no fall or stall** in any of the 14 cases; yaw-at-speed score ≥ 0.6.
4. Kill rule: nominal held < 7.55 m/s at iteration 300 with the anchor on.

The NoAnchor run measures what the anchor buys (for the report).

## 50. Four GPUs, four questions from S6 1000 (implemented 16 Nov, not trained)

One command starts four runs, each answering one question, all warm-started from Speed6 `model_1000` and judged by the same tools against the same baseline.

| GPU | run | question | answer rule |
|---|---|---|---|
| 0 | Q1 `Sprint10Robust` (§49: lanes, feasible-speed pay, curbs, teacher anchor) | Can S6 1000 pass the gate and the stand-in without losing its speed? | YES if a checkpoint holds ≥ 7.65 m/s, passes every proxy gate case and fails fewer stand-in rollouts than S6 1000 |
| 1 | Q2 `Sprint10RobustNoAnchor` (same env, plain CaT PPO) | Is the teacher anchor what keeps the speed? | NEEDED if Q1 holds ≥ 0.10 m/s more at equal or better stand-in results; NOT NEEDED if within 0.10 |
| 2 | Q3 `Sprint10Speed6Knee70` (Speed6, calf kp / kd 70 / 2) | Is the plateau set by the knee's PD stiffness? | YES if ≥ +0.15 m/s over S6 1000; NO if ≤ +0.10 |
| 3 | Q4 `Sprint10Speed6Tall` (Speed6, tall default pose) | Is the plateau set by the leg geometry? | same as Q3 |

Why these two structural probes: the stance lasts 37 ms (under two policy steps), so the leg PD is the stance controller, and the stance leg has stayed at 0.38 m through two height rewards. Q3 and Q4 separate a controller limit from a geometry limit. Both change hardware-coupled values: calf gains, untested by xTerra, and a default pose that differs from the README start in `INIT_STATE`. A YES is a lead for the team and xTerra, not a submission. The run-to-run spread of held speed in the Speed line is about ±0.1 m/s, hence the 0.15 threshold.

```bash
cd ~/rith-hsl; eval "$(conda shell.bash hook)"; conda activate dhav
git pull --ff-only origin rith-run
PYTHONPATH=$PWD python scripts/four_questions.py train --s6 <Speed6 run 2026-11-15_18-48-29>/model_1000.pt
PYTHONPATH=$PWD python scripts/four_questions.py eval            # every few hours; skips finished checkpoints
PYTHONPATH=$PWD python scripts/four_questions.py eval --final    # after training: proxy + stand-in on the best
PYTHONPATH=$PWD python scripts/four_questions.py report
```

Outputs: `analysis/four_questions/{usage,proxy,gate}/<label>/`, `report.md`, logs `logs/console/four_q{1..4}.log`.

## 51. Four questions: results (16 Nov)

Runs `2026-11-16_02-48-15` (§50), all warm-started from Speed6 `model_1000`. Evaluation by `scripts/four_questions.py` (cluster: `analysis/four_questions/`):

- `motor_usage_dhav1w.py --v 8.5`: one 100 m dash from standing at an 8.5 command. 8.5 is the stick; "held" is the speed the robot reaches.
- Proxy `--vmax 8.5 --mc 8` and stand-in `--vmax 7.5 --seeds 3`, both on each run's best checkpoint.

### 51.1 Held speed per checkpoint (m/s; 100 m time in s)

| it | Q1 Robust + anchor | Q2 Robust, no anchor | Q3 Knee70 | Q4 Tall |
|---|---|---|---|---|
| 0 | 7.84 / 14.68 | 7.85 / 14.70 | 7.65 / 14.78 | 7.57 / 14.88 |
| 100 | 7.71 / 14.50 | 7.57 / 14.88 | 7.50 / 14.96 | **7.89** / 14.60 |
| 200 | 7.20 / 15.46 | 7.57 / 14.94 | 7.41 / 15.18 | 7.51 / 14.96 |
| 300 | 7.79 / 14.68 | 7.47 / 15.12 | 7.49 / 15.44 | 7.68 / 14.64 |
| 400 | **7.86 / 14.28** | 7.48 / 15.10 | 7.65 / 14.98 | 7.81 / 14.56 |
| 500 | 7.79 / 14.58 | 7.42 / 15.04 | **7.66** / 14.76 | 7.70 / 14.76 |
| 600 | 7.64 / 14.98 | 7.63 / 14.86 | 7.65 / 14.96 | 7.75 / 14.64 |
| 700 | 7.84 / 14.64 | 7.69 / 14.74 | 7.62 / 14.84 | 7.74 / 14.66 |
| 800 | 7.64 / 14.82 | 7.56 / 14.92 | 7.37 / 15.20 | 7.75 / 14.66 |
| 900 | 7.72 / 14.54 | 7.46 / 15.10 | 7.66 / 14.82 | 7.72 / 14.72 |
| 1000 | 7.75 / 14.86 | 7.41 / 15.12 | | |
| 1100 | 7.85 / 14.84 | 7.46 / 15.10 | | |
| 1200 | 7.68 / 14.80 | 7.50 / 15.20 | | |
| 1300 | 7.74 / 14.84 | 7.46 / 15.12 | | |
| 1400 | 7.34 / 15.18 | 7.34 / 15.18 | | |
| **mean, its 100-1300 (Q3 / Q4: 100-900)** | **7.71** | 7.51 | 7.57 | 7.73 (300-900) |

No dash fell. Baseline S6 1000 under the same tool: 7.76 m/s, 14.60 s.

### 51.2 Proxy and stand-in

| policy | best 1 s | proxy gate | gate failures | field top | yaw at speed | stand-in (14 cases × 3) |
|---|---|---|---|---|---|---|
| S6 1000 | 7.81 | 56/57 | `terrain_curbs_v1` | 6.63 | – | 9/42 failed: blocks, payload10, payload15, rough |
| Q1 400 | 7.89 | **55/57** | `terrain_curbs_v1`, `terrain_blocks_v1.5` | **6.96** | 0.37 | 9/42 failed: same four cases |
| Q2 0 | 7.93 | 56/57 | `terrain_curbs_v1` | 6.40 | 0.30 | 9/42 failed: same four cases |
| Q3 500 | 7.75 | 56/57 | `terrain_curbs_v1` | 6.43 | 0.28 | not run |
| Q4 100 | 7.95 | 56/57 | `terrain_curbs_v1` | 6.33 | 0.29 | not run |

### 51.3 Reading

- **One dash per checkpoint is noisy.** Neighbouring checkpoints differ by 0.1-0.2 m/s: Q1 7.86 → 7.79 → 7.64, and Q1 200 reads 7.20 between 7.71 and 7.79. So runs are compared by their mean over the checkpoints, not by their best one.
- **The script's verdicts for Q2 and Q4 are wrong.**
  - Q2: `four_questions.py report` picked Q2's best checkpoint, and that was iteration 0, which is essentially S6 1000. So its Q2 verdict ("anchor not needed") is wrong.
  - Q4: the "unclear" verdict rests on one high reading at iteration 100.
  - The answers below use the means.

| question | answer | evidence |
|---|---|---|
| Q1: can S6 1000 pass the gate and the stand-in without losing speed? | **Speed kept, robustness not yet.** | Mean 7.71 m/s (best 7.86, 100 m 14.28 s); field speed +0.33 m/s (6.63 → 6.96): the grass lane works. But at iteration 400 the stand-in fails the same 9/42 (blocks, payload10, payload15, rough), and the proxy gate also fails `terrain_blocks_v1.5`. Iteration 400 is early: severity rises 0.1 per 50 iterations at most, so later checkpoints must be tested before a final answer. |
| Q2: is the teacher anchor what keeps the speed? | **Yes, needed.** | Q1 − Q2 = +0.20 m/s on the mean; Q1 is faster at 12 of 13 checkpoints (100-1300). Without the anchor, held speed falls to 7.4-7.6 by iteration 300 and stays there. |
| Q3: is the plateau set by the knee's PD stiffness? | **No.** | 7.65 right after the gain change (iteration 0) and never back above the baseline (mean 7.57, best 7.66); field 6.43 (−0.20). |
| Q4: is the plateau set by the leg geometry (taller default pose)? | **No.** | 7.89 at iteration 100 is a single reading; iterations 300-900 average 7.73, at the baseline; field 6.33 (−0.30). |

### 51.4 What follows

- **Speed:** neither the knee's PD stiffness nor a taller default stance moves the 7.6-7.8 m/s plateau. Both probes changed hardware-tested values and both are closed. The leads left from §46 / the project's speed-plateau note are the trunk counter-rotating against the sweeping legs, and the gait basin (one warm-started gait since stride3). Neither is tested.
- **Robustness: the stand-in's rough and blocks cases are outside the training world.**
  - The stand-in runs 6-10 cm blocks and 10 cm rough at 7.5 m/s. Since the speed probe the rough column tops out at 5 cm (`_ROUGH_NOISE` (0.005, 0.05)), and obstacles are at most 10 cm on 8 % of the envs. No lane hardens terrain.
  - The payload cases fail although the payload lane exists: check how far its severity got.
- **Report script:** judge by the mean over checkpoints, exclude iteration 0 from "best", and use several dashes per checkpoint.

### 51.5 Open checks

1. Q1 and Q2 `model_1400` give identical numbers (7.34 m/s, 15.18 s). Compare the files (`md5sum`).
2. Read the `Curriculum/robust_lanes/sev/*` and `cap/*` curves of Q1: did each lane reach severity 1?
3. Find the failure reasons for curbs and blocks: `analysis/four_questions/proxy/q1_400/falls.md`.
4. Run the stand-in on Q1 1100 (7.85 m/s) and 1300 (7.74).

## 52. Robust7.7 (Q1) diagnosis: the lanes never hardened; late checkpoints on the stand-in (16 Nov)

Checks from §51.5 on the Q1 run (`highspeed_stride3_gait_sprint10_robust/phase3/2026-11-16_02-48-15`).

### 52.1 The identical `model_1400` numbers

The Q1 and Q2 `model_1400_jit.pt` files differ (md5 `50e2b2e6…` vs `418e7b97…`). The identical 7.34 m/s / 15.18 s is a coincidence.

### 52.2 Lane curriculum (TensorBoard, iterations 0-1496)

| signal | grass | payload | push | turn |
|---|---|---|---|---|
| `sev` | **0.00 the whole run** | **0.00** | **0.00** | **0.00** |
| `cap` (m/s) | 6.00, never moved | 6.00, never moved | 7.00, never moved | – |
| `fall` (share of episode ends that terminated) | 0.25 → 0.30-0.40 | 0.25 → 0.31-0.38 | 0.26 → 0.31-0.39 | 0.25 → 0.33-0.38 |
| `ratio` (speed / lane cap, clipped steps) | 0.84-0.89 | 0.84-0.88 | 0.75-0.78 | – |

`Loss/anchor_kl`: 0 at iteration 0, **34.9 at ~190**, then 2.4-8.9.

**Reading.**

- **The severity gate was wrong.** It raised a lane's severity only when the lane's fall share was ≤ 8 % (`robust_lanes`, `sev_fall_up`), and lowered it above 20 %. But in this world 25-40 % of all episode ends are terminations in every lane, including the turn lane, whose world at severity 0 equals the speed lane's. That is the base termination rate of the Speed6 world (fast dashes on the rough / obstacle columns, the 55° cut, self-contact). So no lane ever qualified: all four sat at severity 0 for 1500 iterations.
- **The caps never moved either.** They needed falls ≤ 5 %.
- **What Q1 actually trained at severity 0.** At severity 0 every lane's randomisation equals Speed6's: friction 0.6-1.2, motors ×0.95-1.05, latency ≤ 20 ms, payload 5-11 kg at 0.6 of the COM box, pushes 50-150 N. So Q1 trained the Speed6 world plus these things that do not depend on severity:
  - the curb columns and the `stall` penalty;
  - the turn lane (turn dashes, yaw pay ×3);
  - reward-side speed caps of 6 / 6 / 7 m/s on 45 % of the envs;
  - the speed-lane envelope;
  - the teacher anchor.
- **Correction to §51.** The +0.33 m/s field-world speed of Q1 400 (6.96 vs 6.63) did not come from a grass lane hardening. The grass lane never left Speed6's friction range. Its cause is one of the severity-independent changes above, most likely the speed caps or the curbs. It is not identified.
- **Anchor.** The KL spike at ~190 matches the dip of Q1 200 (7.20 m/s): the policy moved far from the teacher before the anchor pulled it back. From ~375 on it stayed at 2-9.

### 52.3 Proxy failures of Q1 400 (`falls.md`)

`terrain_blocks_v1.5` (90 scattered 6-10 cm blocks at 1.5 m/s) failed:

- both rear wheels were airborne for 0.30 s (a normal swing is 0.02 s);
- then the front-left wheel touched down at 726 N, 3.2× body weight;
- the robot pitched nose down and the trunk hit a block at t = 11.16 s.

That is a hop at low speed, not a tip at speed. S6 1000 passed this case. `terrain_curbs_v1` still fails as in S6 1000; its trace was not read.

### 52.4 Stand-in on late Q1 checkpoints (`hidden_gate_dhav1w.py --vmax 7.5 --seeds 3`)

| case (3 seeds) | S6 1000 | Q1 400 | Q1 1100 | **Q1 1300** |
|---|---|---|---|---|
| slam, brake, turn, slalom, push (at 7.5), mu12, stand | pass | pass | pass | pass |
| blocks (6-10 cm at 7.5 m/s) | **fail** | **fail** | pass 3/3 | **pass 3/3** |
| rough (10 cm at 7.5 m/s) | fail | fail | 1 fail (progress 0.64 < 0.70) | 1 fail (trunk + FR calf / hip self-contact) |
| grass | pass | pass | 1 fail (FL thigh / trunk self-contact) | pass |
| mu04 | pass | pass | 1 fail (FR thigh / trunk self-contact) | pass |
| push_mid (250 N at 3.75 m/s) | pass | pass | 1 fail (RL / RR wheel self-contact) | pass |
| payload10 (10 kg at a full COM corner) | fail | fail | **3/3 fail** | **3/3 fail** |
| payload15 | fail | fail | **3/3 fail** | **3/3 fail** |
| **rollouts failed** | 9/42 | 9/42 | 10/42 | **7/42** |
| ladder (nominal / worst, 1-7.5 m/s) | | | 0 falls | 0 falls; 7.51 / 7.16 at 7.5 |

How the payload rollouts fail (Q1 1100 and 1300): either a stall with the line not reached (3.1-5.0 m/s average), or a rollover to 71-74° roll toward the loaded side with self-contacts (FL hip / calf against RL wheel). Every policy so far fails all six. The training payload never left 5-11 kg at 0.6 of the COM box, because the payload lane stayed at severity 0, and the stand-in puts 10 / 15 kg at the full ±7 / ±7 / +14 cm corners.

### 52.5 What worked, what did not

| | evidence |
|---|---|
| **Worked:** speed kept with the anchor | Q1 mean held speed 7.71 m/s (S6 1000 7.76); without the anchor 7.51 (§51) |
| **Worked:** blocks at 7.5 m/s in the stand-in | fail on S6 1000 and Q1 400 → 3/3 pass on Q1 1100 and 1300 |
| **Worked:** fewer stand-in failures late in the run | 9/42 → 7/42 (Q1 1300); turn, slalom, push, brake, mu 0.4 / 1.2, stand all clean |
| **Worked:** field-world speed | 6.63 → 6.96 m/s (Q1 400); cause not identified (§52.2) |
| **Failed:** the lane curriculum | absolute 8 % fall gate against a ~30 % base termination rate: every severity stayed 0, every cap stayed at its start |
| **Failed:** payload at the full COM corner | 6/6 fail on every policy (stalls and rollovers) |
| **Failed:** curbs at 1 m/s (proxy gate) | still fails on Q1 400, as on S6 1000; the curb columns and `stall` did not fix it (Q1 1300 not run on the proxy) |
| **Failed:** blocks at 1.5 m/s (proxy gate) | new failure on Q1 400 (a rear-leg hop) |
| **Mixed:** rough 10 cm at 7.5 m/s | 1 of 3 still fails at 1100 / 1300; the training rough column tops out at 5 cm |
| **Watch:** self-contacts | 3 of the 1100 failures are self-contacts (grass, mu04, push_mid), none at 1300 |

### 52.6 Next (not implemented)

1. **Fix the severity gate (code).** Judge each lane against the speed lane's fall share in the same window, not an absolute 8 %:
   - severity up when `fall_lane ≤ fall_speed + 0.05`;
   - down when `fall_lane > fall_speed + 0.15`;
   - the same relative test for the caps.

   Or start the robustness lanes at severity 0.5. The speed lane's ends are already counted (`st["ends"]` covers every lane).
2. **Terrain.** Rough column noise 0.005-0.05 → up to 0.10 m (scaled with difficulty), so 10 cm rough at speed is trained.
3. **Payload.** With the gate fixed, the payload lane reaches the full corners. If it still fails, add a payload lane with heading hold against ±4 N·m from the start.
4. **Warm start.** Q1 1300 (7/42 stand-in failures, held 7.74 m/s). Run the proxy on Q1 1300 first: curbs and blocks 1.5 are still the gate items.

## 53. Official results so far, and the three eval scripts compared (17 Nov)

### 53.1 Official leaderboard

- **12 Nov, Soumil's model:** fell, at a peak vx of ~6 m/s.
- **16 Nov, Arpit's model:** did not fall, stable at 5.54 m/s.

Arpit's model had passed Deva's scenario sweep first. From now on that sweep (`scripts/eval_scenario_dhav1w.sh` on branch `deva-split-arch`, commit `143ee7e`) is the pre-submission check; `CLAUDE.md` §7 has how to run it. The proxy, the stand-in and Manit's test stay as diagnosis tools.

### 53.2 Comparison

| | **Deva: scenario sweep** (`eval_scenario_dhav1w.sh`) | **Rith: leaderboard proxy + stand-in** (`leaderboard_eval_dhav1w.py`, `hidden_gate_dhav1w.py`) | **Manit: sprint test** (`scripts/sprint_eval/sprint_eval_dhav1w.py`) |
|---|---|---|---|
| Simulator / robot | MuJoCo, official `dhav1w.xml` (wheels condim 6, 0.8 / 0.02 / 0.01) | same | same |
| **Test speed** | **the policy's own `deploy.yaml` limits** (max vx, max wz) for every case | `--vmax` (we used 8.5 for the proxy, 7.5 for the stand-in) | fixed 6 m/s stick (flat also 4 / 5 / 6.5) |
| Structure | one factor per case (A-G) + 3 stacked cases (H); ~110 runs at 3 seeds | proxy: 57 gate scenarios + ladder (nominal / field) + MC worlds + 12-dash series + stress; stand-in: 14 cases × N seeds, **every rollout in a random worst-case world** | 70 runs: flat + 11 training terrains × 2 difficulties × 3 seeds |
| Payload | **10 / 15 / 20 / 25 kg × {none, ±7 x, ±7 y, +14 z, corner}** at max vx (28 runs) | stand-in 10 / 15 kg at the 4 corners at the limit; proxy: payload dash | none |
| Pushes | 250 N × 0.1 s: standing, half / max vx, in a turn, while braking, backward, 3 alternating | 250 N at the limit and at half (stand-in); proxy at speed and standing | none |
| Friction | **mu 0.3 / 0.5 / 1.2, patches 0.2-1.0, split-mu, a drop onto mu 0.2, turn on 0.3** | 0.4-1.2 random; grass 0.4-0.6 with rolling 0.015-0.02 (stand-in); field world mu 0.6, rolling 0.02 (proxy) | training default |
| Rolling resistance / soft ground | XML default (0.01) only | randomised 0.005-0.02, softness (stand-in, field) | default |
| Terrain | uneven 4 / 6 / 8 cm (with potholes), 10 cm bars, blocks, step, mixed, **at max vx** on a 4 m wide track | 10 cm rough and 6-10 cm blocks at the limit (stand-in); curbs at 1 m/s, blocks at 1.5, rough 10 cm at 2 m/s, 5 cm rough at speed (proxy gate) | random rough, perlin, waves, washboard, rubble, ridges, obstacles, steps, slopes, stairs, side slope at 6 m/s (slopes / stairs out of scope) |
| Sim-to-real | latency 10 / 20 / 30 ms, obs noise + encoder bias, **Kp / Kd ×0.8 / 1.2**, torque ×0.8, each alone | latency 0-40 ms, motors ×0.85-1.10 per joint, obs noise, gyro bias, IMU tilt, encoder bias, all at once (stand-in) | none |
| Control | drift, spin, turn at max vx ± max wz, backward, lateral, stop from max vx, random commands | yaw steps and slalom at the limit, brake, stand, tracking ladder 1 → limit | drift and heading change reported |
| Driver | line-hold yaw correction on the dashes (drift does not fail a dash) | proxy: line-hold on some cases; stand-in: none | none |
| Fail rule | per run: `fell` (70° or trunk contact), not `completed` (incl. `stuck` 5 s), `self_collision`. Summary script `_sweep_summary.py` **missing from the branch** | proxy: one gate fail = stability not met (sim score 0); stand-in: READY only if every rollout passes (fall, self-contact, progress < 0.7, no finish) | `FELL`, `TRUNK`, `slow` (100 m not reached) |
| Reports speed | `dash_time_s`, `vx_held` (0.5 s), `speed_peak` | `top_speed_1s` (the leaderboard measure), 100 m time, ladder | average and top speed, drift |

### 53.3 What the differences mean

- **The deploy limit is the test speed in Deva's sweep, as in xTerra's evaluator (it reads `deploy.yaml`).** Arpit's model was tested, and runs officially, around its own limit (stable at 5.54 m/s). Every Speed-line `deploy.yaml` says `lin_vel_x` max 9 and `ang_vel_z` max 1, so as they are, our models would be swept at a 9 m/s stick: 25 kg corner payloads, mu 0.2 and 10 cm bars all at 9. Choosing the deploy limit is part of passing.
- **Deva's sweep is harder than ours on payload (to 25 kg), low friction (to 0.2, split-mu), and PD gain error (Kp / Kd ±20 %).** Every one of our policies already fails 10 / 15 kg at the corners in the stand-in (§52.4).
- **Ours is harder on combined worst cases.** The stand-in stacks friction, motors, latency to 40 ms, IMU tilt and noise in every rollout. Ours also has the grass / rolling-resistance world, which Deva's does not model.
- **Manit's** is the only one with the training terrains at difficulty and drift without a driver. It has no payload, push, friction or latency, so passing it says little about the official check.
- **Agreement with official results so far:** only Deva's sweep has a confirmed pass (Arpit). Ours has not been compared with an official result: S6 1000 / Q1 1300 have not been submitted. One data point is not a calibration. Run all three on the next submission candidate and on Arpit's model to see which disagree.

### 53.4 Next

1. Bring Deva's three files onto `rith-run` (`CLAUDE.md` §7.2).
2. For each kept model (`~/keep_16nov`: Q1 1300, Q1 400, S6 1000, S9 2700), write deploy copies with `lin_vel_x` max 6.0 / 7.0 / 7.5 and `ang_vel_z` max 0.5. Run the sweep with `-- --deploy-cfg <copy>` on each, and take the highest limit with no failed run.
3. Expected first failures: group C (payload ≥ 15 kg at a corner) and F (mu ≤ 0.3).

## 54. Judge's answers (16 Nov), the payload fix in Deva's sweep, and eval conditions beyond the spec (17 Nov)

### 54.1 Judge's answers (Discord, 16 Nov; also in `CLAUDE.md` §1, items 9-10)

- **Payload cap: 10 kg**, as in the problem statement. "At least 10 kg" does not mean more.
- **The hidden sim eval has no heading control.** Nothing corrects the robot's heading if it loses track, e.g. after hitting an obstacle.

### 54.2 Changes on `rith-run`

- **Deva's sweep files brought over** from `deva-split-arch` (`143ee7e`): `scripts/eval_scenario_dhav1w.sh`, `eval_scenario_dhav1w.py`, `_track_builder.py`.
- **`eval_scenario_dhav1w.sh`:** group C payload `for kg in 10 15 20 25` → `for kg in 10`. That is 7 runs (10 kg × none / ±7 x / ±7 y / +14 z / corner) instead of 28; the full sweep is now 93 runs at 3 seeds. This is the only condition changed.
- **`scripts/_sweep_summary.py` (new; the sweep called it, but it was not on the branch):**
  - per run, PASS = not fell, completed (incl. not `stuck`) and no self collision; a missing `metrics.json` = ERROR;
  - writes `<out>/summary.md` and `summary.csv`; exit 1 unless every run passes.
- **Checked in the cloud container** on a smoke checkpoint: `--dry-run` (93 runs, 7 in C); groups A + C ran; the summary was written.

### 54.3 Eval conditions beyond the problem statement / README / judge (NOT changed; a team decision)

| script | case | what it does | spec | verdict |
|---|---|---|---|---|
| Deva | D `brake_front`, D `max_back` | 250 N push from the front while braking; from behind at max vx | PDF: "the **lateral** push will be of 250 N for 0.1 s" | **beyond**: not lateral |
| Deva | D `max_three`, D `turn_*_out` | 3 alternating pushes in one dash; a push outward during a max-vx turn | lateral 250 N, count not stated | **at the edge**: lateral, but repeated or combined with a turn |
| Deva | G `kp_0.8` / `kp_1.2` / `kd_0.8` / `kd_1.2`, `torque_0.8` | leg PD gains ±20 %, motor torque ×0.8 | judge (14 Nov): the final eval uses the `dhav1w_constants` characterisation; PDF: sim-to-real is for "minor differences" | **beyond** the official characterisation (a robustness margin, not a spec case) |
| Deva | G `latency_30ms`, H 20 ms | 30 / 20 ms actuator latency | not stated | **not in the spec** |
| Deva | F `mu_0.3`, `patches` (0.2-1.0), `split_*_ice` (0.2), `drop_and_brake` (0.2), `turn_mu_0.3` | very low friction, ice strips | PDF: "surface friction cannot be assumed"; run on a football field | **not bounded by the spec**; 0.2 is ice, beyond a grass field |
| Deva | H `stack_*` | 10 kg corner + 3 × 250 N + random mu 0.3-1.0 + 20 ms + noise, on flat / uneven / bars | each factor alone ≈ spec; never stated together | **beyond**: stacked worst case |
| Deva | C `m10_corner` | 10 kg with the COM shifted +7 / +7 / +14 cm at once | "±7 cm in x & y and +14 cm in z" | **within** (worst-case reading) |
| Deva | A / D / E / F / H dashes with `--heading-hold line` | a driver keeps the robot on the track centre line | judge: the hidden sim has **no heading control** | **more lenient** than the hidden sim |
| Rith | stand-in `payload15` | 15 kg at the COM corners | judge: 10 kg cap | **beyond** (skip with `--only`; the code is unchanged) |
| Rith | stand-in worst worlds | latency to 40 ms, motors ×0.85-1.10 per joint, friction 0.4, rolling 0.02, IMU tilt / gyro bias | not stated | **not in the spec** (our margin) |
| Manit | `slope_*`, `stairs_*`, `side_slope_d1` | slopes, stairs | PDF: flat + uneven, ~10 cm obstacles | **beyond** (out of scope since §40.1) |

Everything else in the three scripts is within the spec:

- 10 cm bars / blocks / steps and 4-8 cm uneven ground at max vx;
- 250 N lateral pushes standing, at half and at max vx;
- spin, turn at max vx, backward, lateral, stop from max vx, random commands;
- 70° fall and self-collision rules;
- speeds from `deploy.yaml`.

### 54.4 Heading hold switched off (17 Nov, team decision)

`scripts/eval_scenario_dhav1w.sh` now runs every case with `--heading-hold off` (variable `HEADING_HOLD`, default `off`). The 7 changed cases are A and the D / E / F / H dashes (via `DASH`), B `backward`, B `stop_from_max`, D `half_*`, D `brake_front` and F `drop_and_brake`.

Reason: the judge (16 Nov) confirmed the hidden sim eval has no heading control. With the driver on, a policy that drifts off the line is steered back, so a pass did not prove the policy holds its own heading. Lateral drift and heading change now count as they will in the hidden eval. A run that drives off the 4 m wide track ends when the terrain ends.

`HEADING_HOLD=line` restores Deva's original driver, for diagnosis only.

## 55. Robust2 (`HighSpeedStride3GaitSprint10Robust2`): the lane gate that hardens, rough to 10 cm, payload at the judge's cap (implemented 17 Nov, not trained)

Warm start: Robust7.7 (Q1) `model_1300` (`~/keep_16nov/q1_1300/model_1300.pt`). Robust7.7's env and the anchored runner, plus three changes:

| | change | why (§52) |
|---|---|---|
| G | `curriculums.robust_lanes` gets `ref_lane`: thresholds are relative to the speed lane's fall share in the same window. Severity +0.1 at ≤ ref + 5 points, −0.1 above ref + 15; caps +0.25 at ≤ ref + 3 (and speed ratio ≥ 0.85), −0.25 above ref + 10. Severities start at 0.3 | the absolute 8 % gate never fired against a 25-40 % base termination share; every severity stayed 0 |
| R | random-rough column noise 0.005-0.05 m → 0.005-0.10 m, `scale_with_difficulty=True` (flat on row 0, 10 cm on the hardest row) | the stand-in's 10 cm rough at 7.5 m/s fails 1/3; training never exceeded 5 cm |
| P | payload lane hard end 0-15 kg → 5-10 kg, corners 0.5 → 0.6, full COM box | judge (16 Nov): the payload cap is 10 kg; payload10 at a corner fails 3/3 |

- `ref_lane=None` (the default) keeps the old absolute behaviour, so Robust7.7 is unchanged.
- The all-env Speed6 payload (5-11 kg at 0.6 of the box), the network, the observations, the gains and `deploy.yaml` are unchanged. `deploy.yaml` is byte-identical to Speed6's.
- New TensorBoard key: `Curriculum/robust_lanes/fall/speed` (the reference).
- The anchor's teacher is the warm-start policy (Q1 1300).

Checked in the cloud CPU container:

- tests 25 passed, including `test_robust_lanes_relative_gate` (every lane at the speed lane's fall share → +0.1; one lane 30 points worse → −0.1) and `test_robust2_cfg`;
- `train.py` 2 iterations on 48 CPU envs with a warm start;
- severities logged at 0.3.

What to watch:

- `sev/*` should climb from 0.3 within the first ~300 iterations; if not, read `fall/<lane>` against `fall/speed`;
- `cap/*` should rise from 6 / 6 / 7;
- held speed on the speed lane (`motor_usage --v 8.5` per 100 iterations) ≥ 7.65.

Judge every checkpoint with Deva's sweep (§54: payload 10 kg, heading hold off) at the deploy limit you intend to submit, plus the stand-in without `payload15`.

## 56. Arpit's submitted model vs Q1 400 on the three evals; a race in Deva's track writer (17 Nov)

Arpit's 16 Nov submission (`logs/teammates/arpit/5.54_not_fell`, MoE actor, `deploy.yaml` 5.5 m/s / ±1 rad/s; officially no fall, stable at 5.54 m/s) and Robust7.7 Q1 400 were run through the same three evals. Q1 400 used a deploy copy at 7.5 m/s / ±0.5 rad/s, in `~/eval_q1_400_v7.5`.

### 56.1 Results

| eval | Arpit (5.5 m/s) | Q1 400 (7.5 m/s) |
|---|---|---|
| Deva's sweep (10 kg, heading hold off) | 73/93: **3 falls, all in H** (stacked, beyond the spec), 12 stuck, 5 self-contact only | 72/93 (dash_flat passes on the rerun after the §56.3 fix): **6 falls inside the spec**, 3 stuck with a sideways / corner 10 kg payload, 3 bars runs that finished with a 0.00 s self-contact, 9/9 H failed |
| proxy (`leaderboard_eval`) | top 5.55, 100 m 19.2 s; gate 49/51, fails only our extra worlds (`dash100_field`, `dash100_s2r`: FL–RL wheel contact) | top **7.50**, 100 m **14.8 s**; gate 51/53, fails **`terrain_curbs_v1`, `terrain_blocks_v1.5`** |
| field-world top speed | 4.89 | **6.92** |
| stand-in (no `payload15`) | 16/39 clean | **33/39** (fails blocks, payload10, rough) |
| Manit (in scope, at the policy's limit) | 49/55 ok (fails obstacles d1, steps) | 39/55 ok (trunk hits on d1 waves / washboard / rubble / ridges, at 7.5 vs 5.5 m/s) |

### 56.2 Reading

- **Arpit's failures in Deva's sweep** (heading hold off):
  - 5 are wheel-to-wheel brushes (FL–RL or FR–RR, 0.01-0.07 s) on runs that finished 100 m;
  - 3 are stuck runs with a sideways or corner 10 kg payload (51-72 m; with the line driver, all 7 C runs pass, so it is the payload pulling him into a curve);
  - 1 stuck on blocks; 2 latency 20 / 30 ms; 9 stacked.
  - He passed officially with these brushes, so the official check probably does not fail short wheel-to-wheel contacts. A proposal to count only falls, stuck runs and self-contacts ≥ 0.1 s as failures is pending a team decision. Under that rule he scores 78/93.
- **Q1 400's failures inside the spec:**
  - a fall on the 6 cm uneven dash and on `mixed` s1 at 8 m (t 2.5 s);
  - a roll fall on 10 cm blocks (16 m);
  - roll falls on the 10 cm step in all 3 seeds (8 m, t 2.7 s);
  - stuck from the start (0.3-3.9 m) with 10 kg at y ±7 cm and at the corner.

  Most falls happen ~2.5 s after the start, while it is still accelerating hard onto the first terrain. The payload runs do not get going at all.
- **Verdict.** Q1 400 is 2 m/s faster and much more robust in our harsh worlds. But it fails the checks that agree with the official pass: falls on in-spec terrain in Deva's sweep, and the proxy's curbs / 1.5 m/s blocks gate cases. Do not submit it at 7.5 m/s as is. Robust2 (§55) targets these: 10 cm rough, a payload lane that hardens (10 kg corners, ±4 N·m yaw), curbs.

### 56.3 Fix: a race in `_track_builder.write_track`

- Q1 400's `A/dash_flat_s0` crashed with "ParseXML: empty file `scene_track_15e806f7.xml`".
- Cases with the same track share one file name (a hash of the track). With `--jobs` > 1, one process rewrote (truncated) the file while another was loading it.
- `write_track` now skips the write when the file already holds the same track, and otherwise writes a private temp file and renames it into place (atomic).
- Only `_track_builder.py` changed. No eval condition changed.
- Checked: 11 parallel runs (groups A + G, 9 of them on the same flat track) with no parse error and no leftover temp files.

### 56.4 Q1 400 at lower speed limits (Deva groups A, C, E; 3 seeds)

| limit | A | C | E | falls (distinct tracks) | 100 m dash |
|---|---|---|---|---|---|
| 7.5 | 3/4 | 4/7 | 10/18 | uneven s1, mixed s1, blocks s0, step | 14.8 s (proxy) |
| 7.0 | 4/4 | 4/7 | 7/18 | uneven_8cm s0 + s1, mixed s2, step (+ blocks s2 stopped at 22 m) | 15.4 s |
| 6.5 | 4/4 | 4/7 | 12/18 | bars, blocks s1 + s2 | 16.0 s |

- **The falls do not go away with speed; they move.**
  - The 10 cm step fails at 7.5 and 7.0 but passes at 6.5.
  - The 8 cm uneven ground passes at 7.5 and 6.5 but fails at 7.0.
  - The bars finish at 7.5 and 7.0 (short self-contact only) but fall at 6.5.
  - So the policy is fragile on 8-10 cm obstacles, and the outcome depends on where the wheels meet them. A lower limit does not fix it.
- **step and bars do not vary with the seed** (identical numbers in s0-s2). They count as one trial, not three.
- **Sideways / corner 10 kg (C) fails at every limit, by circling, not by stalling.**
  - Mean vx is about 5.5 m/s, yet the distance along the track stays about 0 (−1.6 to 3.2 m).
  - The off-centre mass makes it turn, and with heading hold off (judge: no heading control) nothing straightens it.
  - The ±7 cm COM shift and the 10 kg mass are both inside the problem statement, so this is an in-spec failure.
- **Verdict:** Q1 400 is not a submission candidate at any limit tested. The fix has to come from training: yaw holding under a sideways payload, and 8-10 cm obstacles.

### 56.5 How to read Deva's sweep; next steps

- **Seeds.**
  - `step_10cm` and `bars_10cm` give identical numbers in s0-s2: the seed changes neither the track nor the run. Count them as one trial each.
  - The other E tracks and A `dash_uneven` do vary with the seed.
- **Tilt margin.** Several passing runs on uneven / blocks / mixed peak at 20-25° tilt. A pass with that much tilt is close to a fall on hardware, where the robot stops at 70° pitch or roll.
- **The 'stuck' status in C is circling.**
  - `vx mean` stays ≈ 5.5 m/s while `dist m` (distance along the track) is about 0.
  - When reading the summary, a large `vx mean` with a small `dist m` means circling or drifting, not stalling.
- **Next steps:**
  - Q1 400 is not a candidate at 7.5, 7.0 or 6.5.
  - Compare Q1 1300 (`analysis/scenario_sweep_dhav1w/q1_1300_v7.5`) the same way. Rerun any case with no `metrics.json`: those runs started before the §56.3 fix.
  - If Q1 1300 shows the same pattern, Robust2 (§55) is the next run, warm-started from Q1 400. Its payload lane hardens to 5-10 kg over the full whole-robot COM box with 60% corner placements and ±4 N·m yaw moments, and its rough terrain goes to 10 cm with curbs. Those are the C and E weaknesses.
  - Proposed addition before starting it (not implemented): a training-side check or reward term that measures holding a straight line with an off-centre payload and no heading command, so circling is caught during training, not only in the sweep.
  - Robust2 is still uncommitted on the PC. Do not start it until the team agrees.


## 57. Robust3, SpeedX and Robust4; held speed and Deva's sweep results (17 Nov)

Commits `cf94981` (Robust2 + Robust3 + SpeedX) and `17647f6` (Robust4). Project notes: `claude/logic-audit-17nov.md`, `claude/robust3-speedx-implemented.md`, `claude/robust3-speedx-results.md`.

### 57.1 What was trained

| task (`...Sprint10<X>-Dhav1w-Phase3`) | built on | change | warm start |
|---|---|---|---|
| `Robust3` | Robust2 (§55) | **S** curb columns lose the 2 m/s stick cap and join the dashes (forward range follows the envelope; reward-side cap starts at 3 m/s, raised by `target_caps`), curbs 0.05 → 0.08 each, flat 0.68 → 0.62; **H** `heading_hold` `max_err` 0.5 → π, new `line_drift` (−1, lateral distance from the commanded straight line, clipped 2 m), both ×3 on the payload lane; **L** `launch_accel` 4.0 → 1.5 | Q1 `model_1300` |
| `SpeedX` | Speed6 | drops `leg_saturation`, `energy_eff_run`, `front_touchdown_ahead`, `front_stance_pitch_up`; thigh kd 1.0 → 0.5 (hip / thigh actuator split; `deploy.yaml` carries it) | S6 `model_1000` |
| `SpeedXKd1` | Speed6 | the same reward drops, thigh kd 1.0 | S6 `model_1000` |
| `SpeedXTall` | Speed6Tall (§50) | the same reward drops + thigh kd 0.5 | S6 `model_1000` moved with `shift_default_pose.py --to tall` |

SpeedX runner: Speed6's (no anchor), entropy 0.004, 1500 iterations. Robust3: the anchored runner, 1500 iterations. One seed each.

Procedure notes:

- `shift_default_pose.py` needs `PYTHONPATH=$PWD` (otherwise `No module named 'xterra_loco'`); `train.py` sets the path itself.
- `--device cuda:N` follows PyTorch's device order, which can differ from `nvidia-smi`'s on a mixed-GPU server. Launch with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<nvidia-smi index> ... --device cuda:0`.

### 57.2 Held speed at an 8.5 command

`motor_usage_dhav1w.py --v 8.5`, one 100 m dash from standing per checkpoint, every 100 iterations. S6 1000 with the same tool: 7.76 m/s, 14.60 s.

| run | it 0 | mean held (it ≥ 100) | best (it) | 100 m at best |
|---|---|---|---|---|
| SpeedX (kd 0.5) | 7.08 | 7.54 | 7.84 (200) | 14.86 s |
| SpeedXKd1 | 7.85 | 7.67 | 7.86 (500) | 14.78 s |
| SpeedXTall (kd 0.5) | 7.03 | 7.59 | 7.72 (1100) | 14.72 s |
| Robust3 | 7.73 | 7.69 | 7.83 (400) | 15.00 s |

- **Thigh kd 0.5: worse.**
  - −0.13 m/s mean against Kd1.
  - The plant change alone costs 0.77 m/s at iteration 0, and training never recovers above the baseline.
- **The four dropped reward terms were not holding speed down.** Kd1's mean is 7.67, against 7.76 for S6 1000.
- **Tall pose: no gain** for the second time (§51).
- **Robust3 kept the speed** (mean 7.69; Q1 7.71) while training curbs at the full stick.
- **Conclusion.**
  - Eight warm-started runs (§51 and here) changed rewards, PD gains or the default pose, and none raised the mean held speed above ~7.7 m/s.
  - Changes inside the stride3 gait basin are exhausted.
  - 8.5 m/s needs a different gait: from scratch, or from a trajectory-optimisation reference.

### 57.3 Deva's sweep on Robust3, with Arpit and Q1 for comparison

Heading hold off, 10 kg payload cap, 3 seeds, 93 runs. Deploy copies with `lin_vel_x` max = the limit and `ang_vel_z` ±0.5. Results in `analysis/scenario_sweep_dhav1w/robust3_<it>_v<limit>/`. "Brush" = self collision ≤ 0.05 s on a run that finished 100 m.

| model @ limit | passed | A | C (10 kg, y ±7 / corner) | E in-spec falls / stuck | E brushes | G | flat 100 m |
|---|---|---|---|---|---|---|---|
| Arpit @ 5.5 (official: no fall, 5.54) | 73 | 1 brush | 3 stuck at 51-72 m | 0 | 5 | latency 20 / 30 ms: self contact 1.2 s | 19.27 s |
| Q1 400 @ 7.5 | 72 | 1 fall | 3 circling, 0.3-3.9 m | uneven, mixed, blocks, step ×3 | bars ×3 | pass | 14.88 s |
| Q1 1300 @ 7.5 | 75 | pass | 3 circling, 5-15 m | not split (6 cases fail) | | pass | 15.19 s |
| **Robust3 400 @ 7.5** | **78** | pass | 3 circling, 1.5-4.0 m | uneven_8cm s0 (roll, 47.8 m), uneven_8cm s1 (pitch, 14.2 m) | mixed s0 | pass | 14.87 s |
| Robust3 1200 @ 7.5 | 72 | pass | 3 circling, 7-13 m | uneven_8cm s0, blocks s0 (roll), blocks s1 (trunk), step ×3 stuck (dist −14.9 m, 42°) | bars ×3 | pass | 14.85 s |
| **Robust3 1499 @ 7.5** | 75 | 1 brush | 3 circling, 10-11 m | **mixed s2 only** (trunk contact, 16.9 m) | bars ×3, blocks s0 | pass | 15.17 s |
| Robust3 1499 @ 7.0 | 75 | 1 brush | 3 circling, 9.5-10 m | mixed s0, step ×3, uneven_8cm s1 (reasons not split) | | pass | 15.82 s |
| Robust3 1200 @ 7.0 | 75 | pass | 3 circling, 8-14 m | blocks ×2, mixed s2, uneven_8cm ×3 (reasons not split) | | pass | 14.96 s |

Readings:

- **B, D, F and G pass on every Robust3 checkpoint at both limits.**
  - Q1 400 had falls in A.
  - Arpit fails G (latency 20 / 30 ms, 1.2 s self contact).
- **C fails in the same 3 cases for every model, Arpit included,** but not in the same way:
  - Arpit drifts slowly: 51-72 m along the track before "stuck", and all 7 pass with the line driver.
  - Ours circle tightly: lateral at the end 39.6 / −39.5 m (y ±7) and 47.3 m (corner) on Robust3 400, against −1.1 to −1.9 m for the cases that pass.
  - Robust3 moved Q1 400's 0.3-3.9 m to 7-14 m on its later checkpoints. `line_drift` is not enough.
  - Arpit passed officially with these 3 C failures. So the official check probably does not run this case at full stick, or it is lenient. Our circling is still much worse than his drift.
- **E depends on the checkpoint and the limit, not monotonically on speed.**
  - The 10 cm step passes at 7.5 for 1499 and 400 but fails at 7.0 for 1499 and at 7.5 for 1200 (where the robot turned round, dist −14.9 m).
  - A lower limit does not fix E; it moves the failures (same as §56.4).
- **Closest to Arpit's official profile: Robust3 1499 @ 7.5.**
  - Its in-spec failures: 1 fall (mixed s2), short wheel brushes (Arpit had 6), and the 3 C cases (Arpit had them too).
  - Its flat dash is 2 m/s faster (15.2 s against 19.3 s).
  - Robust3 400 @ 7.5 passes more runs (78) but has 2 falls on 8 cm uneven ground.
  - Submitting either is a team decision.
- **Tilt.** Robust3 1499 standing pushes (D `stand_left` / `stand_right`) peak at 22.6-23.0°, against 11-12° for 400 / 1200. Watch this on hardware.

### 57.4 Robust4 (`HighSpeedStride3GaitSprint10Robust4`, implemented 17 Nov, not trained)

Robust3 + three changes against the circling in C. Warm start Robust3 `model_1499`. Anchored runner.

| | change | why |
|---|---|---|
| P | `lane_payload` base ranges = its hard ranges: 5-10 kg, full COM box, 60 % corners, 10 % empty. Payload-lane `yaw_moment` at ±4 N·m from the start. All-env `payload` 5-11 kg at 0.6 of the box → 5-10 kg (judge cap) at 0.8 | The sweep's case was seen only in the 15 % payload lane, and only as its severity gate opened. The gyro sees a circling yaw rate easily, so this is training coverage |
| S | `twist.dash_straight_frac` 0.15 → 0.5 | `line_drift` / `heading_hold` pay only on straight commands; every dash in Deva's sweep is straight |
| H | `line_drift` −1 → −2 (×3 on the payload lane as before) | |

- New test: `test_robust4_cfg` in `tests/test_sprint10_robust3_speedx.py`.
- Checked: `train.py` ran 2 iterations on 48 CPU envs.
- What to check at iterations 300-500, with Deva's sweep at 7.5:
  - C passes, with lateral at the end < 2 m;
  - B / D / F / G still pass;
  - held speed ≥ 7.6.
- If C still circles: the next step is structural. A recurrent or longer-history actor (an integrator of the yaw error) plus a payload estimator head, trained from scratch. Adding an observation is not allowed (judge item 5).

## 58. Robust4 results, and why 10 kg off-centre turns the robot (18 Nov)

Runs: `highspeed_stride3_gait_sprint10_robust4/phase3/<TS>_s1` and `_s2` (seeds 1 and 2), warm start Robust3 `model_1499`, 1500 iterations each (~2 h). Changes: §57.4. Evaluated on the cluster with Deva's sweep (heading hold off, 10 kg cap, 3 seeds, 93 runs) at a 7.5 m/s / ±0.5 rad/s deploy copy, checkpoints 300 / 600 / 900 / 1200 / 1499 of both seeds. Helper scripts (cluster, not in git): `~/r4_sweep.sh` (deploy copy + sweep), `~/r4_profile.py` (classifies failures against Arpit's officially passed profile).

### 58.1 Deva's sweep at 7.5 m/s

"Hard" = in-spec fall, in-spec stuck run, or self-contact ≥ 0.1 s. "Beyond" = H, G latency 20 / 30 ms, Kp / Kd / torque, D `brake_front` / `max_back` (§54.3). Every row also has the 3 C failures (sideways / corner 10 kg) and the 9 beyond-spec failures.

| checkpoint | passed | hard (in-spec) failures |
|---|---|---|
| s1 300 | 68 | dash_uneven, blocks, mixed, step ×3, uneven_8cm stuck |
| s1 600 | 75 | blocks, step ×3, uneven_8cm |
| s1 900 | 74 | dash_uneven, mixed ×2, uneven_8cm |
| s1 1200 | 75 | dash_uneven, mixed, step ×3 (stuck at 80 m), drop_and_brake |
| s1 1499 | 70 | backward stuck, blocks, mixed, step ×3, drop_and_brake |
| s2 300 | 76 | step ×3 |
| s2 600 | 74 | dash_uneven ×2, blocks ×3, mixed stuck |
| s2 900 | 67 | random_cmds, bars ×3 (stuck, −9 m), blocks ×2, mixed, step ×3 |
| **s2 1200** | 72 | **blocks s2 only** (+ 8 wheel brushes < 0.1 s) |
| s2 1499 | 75 | bars ×3, blocks ×2 |
| *Robust3 1499 (reference)* | 75 | *mixed s2 only* |
| *Robust3 400* | 78 | *uneven_8cm ×2* |

- **No Robust4 checkpoint beats Robust3 1499.** The best, s2 1200, ties it (one in-spec fall) with more brushes.
- **E still fails and the failures move** between checkpoints and seeds (§56.4 again). The 10 cm step fails on 7 of 10 checkpoints.
- **C fails on every checkpoint of both seeds**, the same 3 cases, lateral 40-68 m at the end.

### 58.2 Training curves (s2, TensorBoard, first → last)

| key | first | last |
|---|---|---|
| `robust_lanes/sev/payload` | 0.30 | 0.90 |
| `robust_lanes/sev/grass, push, turn` | 0.30 | 1.00 |
| `robust_lanes/fall/payload` | 0.25 | **0.49** |
| `robust_lanes/fall/grass, push, turn` | 0.24-0.27 | 0.43-0.50 |
| `robust_lanes/fall/speed` | 0.27 | 0.39 |
| `robust_lanes/cap/payload, grass, push` | 6 / 6 / 7 | 6 / 6 / 7 (never moved) |
| `target_caps/cap/curbs, obstacles, rough` | 3 / 4.5 / 5 | unchanged |
| `target_caps/fall/curbs` | 0.29 | 0.67 |
| `Episode_Reward/line_drift` | 0 | −1.15 |
| `Episode_Reward/heading_hold` | 0 | −0.27 |

The relative gate raised every severity to 0.9-1.0, so training got harder, but no lane learned to cope: fall shares doubled and no cap moved. `line_drift` cost only −1.15 per episode, too little to change behaviour.

### 58.3 C: a steady yaw-rate bias, not circling and not a launch kick

s2 1200 at 7.5: `m10_y+7` heading error 138° (peak = final), lateral 54 m, 16 m along the track; `m10_corner` 128°, 65 m, 20 m; `m10_none` 2.5°, 4 m, completed.

Timeseries of `m10_y+7` (`timeseries.npz`):

| t [s] | 0-1 | 1-2 | 2-4 | 4-7 | 7-10 | 10-14 | 14-20 |
|---|---|---|---|---|---|---|---|
| vx | 0.12 | 1.32 | 3.82 | 5.28 | 5.71 | 5.78 | 5.79 |
| wz [rad/s] | −0.05 | −0.04 | **+0.24** | +0.18 | +0.19 | +0.19 | +0.20 |

- While rolling on the wheels (vx < ~3.4 m/s) the payload causes no yaw. The bias appears with the gallop and stays at ~0.2 rad/s for the whole run (a circle of ~29 m radius at 5.8 m/s), towards the heavy side.
- y+7 and y−7 are exact mirrors (±49.3 / ±54.0 m), and the no-payload run is straight: the bias comes from the load acting on the gallop (one wheel down at a time), not from an asymmetric policy.
- The sweep's gyro is noise-free and the yaw command is 0, so the policy sees a 0.2 rad/s error for 18 s and does not correct it. Training gyro noise is ±0.2 rad/s, the size of the bias (hypothesis: the policy treats errors of that size as noise; the exponential yaw-tracking kernel pays almost nothing for them).
- Finishing 100 m on the 4 m track needs a mean bias under ~0.01 rad/s. Arpit (51-72 m before stuck) had roughly 0.03-0.05 and passed officially.

### 58.4 The turn does not depend on speed

C only, s2 1200, seed 0:

| limit | C | lateral at the end (y+7 / corner) |
|---|---|---|
| 5.5 | 4/7 | 49 / 55 m |
| 6.5 | 4/7 | 54 / 61 m |
| 7.5 | 4/7 | 54 / 65 m |

The full sweep at 5.5 m/s is 73/93 and E is worse (8 failures: bars ×3, step ×3, blocks, uneven_4cm). A lower deploy limit fixes neither C nor E.

### 58.5 With the line-holding driver, C still fails

`HEADING_HOLD=line`, s2 1200, 7.5 m/s (the driver sends a corrective yaw command, clipped at the deploy ±0.5 rad/s):

| case | heading hold off | line hold |
|---|---|---|
| m10_y+7 | 16 m along, lateral 54 m | 51 m along, lateral 91 m |
| m10_y−7 | 17 m, −54 m | 50 m, −90 m |
| m10_corner | 20 m, 65 m | 31 m, 75 m |

- The driver gets it further along the track (16 → 51 m) but it still ends far off the line. Arpit's model passes all 7 C cases with the same driver (§56.2).
- Reading: under a 10 kg load 23 cm off-centre, this gallop does not follow a corrective yaw command of up to 0.5 rad/s well enough to cancel a 0.2 rad/s bias. More robust-lane training of this model is unlikely to fix C; it is the gait (and its training) under asymmetric load. Not yet checked: `cmd_wz` against `wz` in the line-hold timeseries (how much of the command is followed).

### 58.6 What worked, what failed

| worked | failed |
|---|---|
| Robust3 1499 stays the best robust checkpoint (1 in-spec fall at 7.5) | Robust4 did not improve E or C on any checkpoint of 2 seeds |
| B / D / F / G pass on almost every checkpoint | Harder lanes doubled the fall shares; no cap moved |
| The diagnosis tools: profile classifier, C at three limits, timeseries, line-hold rerun | Full-severity payload and `line_drift` −2 did not reduce the yaw bias |
| | Lower deploy limits do not fix C or E |

### 58.7 Consequences for the plan

- Backup submission: Robust3 1499 @ 7.5 (same failure pattern as Arpit's officially passed model, plus 1 mixed-terrain fall and an earlier C failure). Submitting is a team decision; check first whether a new submission replaces the ranked 5.54.
- Stop adding robustness on top of the stride3 gallop: three Robust runs have not fixed E or C.
- A new gait (from scratch) should see terrain to 10 cm and the 10 kg off-centre payload from the start through its curriculum, with a yaw-rate error penalty that is steep near zero (linear, not exponential).

## 59. Robust5, the dense checkpoint sweep, all candidates against Arpit, and the first hardware-like ladder (18 Nov)

Code and tools: `CHANGES.md` §50-52. Judge's rulings collected in `docs/judge_discord.md`; outside review and checked claims in `docs/review_18nov.md`. Cluster helper scripts (not in git): `~/r_sweep.sh` (deploy copy at a limit + Deva sweep), `~/r4_profile.py` (in-spec hard / C turn / brush classification), `~/eval_all.sh` + `~/eval_models.txt` (Deva sweep + ladder for a list of models), `~/report_all.py` (combined report).

### 59.1 Dense checkpoint sweep of Robust3 and Robust4 (Deva, 7.5 m/s, 3 seeds, every 100 iterations)

Earlier sweeps used every 300 iterations; failures move between checkpoints, so selection by evaluation was tried first.

| checkpoint | passed | in-spec hard | brushes |
|---|---|---|---|
| **Robust3 1000** | **81/93** | **0** | **0** |
| Robust3 1400 | 74/93 | 1 | 6 |
| Robust3 1499 | 75/93 | 1 | 5 |
| Robust4 s1 1000 | 76/93 | 1 | 4 |
| Robust4 s1 200 | 79/93 | 1 | 1 |
| Robust4 s2 1100 | 79/93 | 1 | 1 |
| Robust4 s2 1200 | 72/93 | 1 | 8 |

Every checkpoint also has the 3 C turns and the 9 beyond-spec failures. Robust3 1000 was never swept before (it sits between the 300-iteration samples).

### 59.2 Robust3 1000 confirmation

| test | result |
|---|---|
| A + E, 10 seeds, 7.5 | 67/71: 3 falls (blocks s8 roll, blocks s9 trunk, mixed s6 trunk), 1 brush |
| full sweep at a 7.7 limit, 3 seeds | 81/93: 0 in-spec failures, 0 brushes (only C and beyond-spec fail) |
| held speed (`motor_usage`) | 7.51 at a 7.5 command, 7.75 at 8.5 |

The clean 3-seed result was partly luck: ~4 % fall rate per terrain run on 10 cm blocks / mixed at 10 seeds.

### 59.3 Robust5 results (E / Y / EY / EYS, warm start Robust3 1499, 1500 iterations each, ~2.2-2.4 h)

Held speed at an 8.5 command, mean over checkpoints 100-1499: E 7.58, **Y 7.17** (model_900 stalled at 0.20), EY 7.73, EYS **7.76**. Dense Deva sweep at 7.5 (3 seeds), best checkpoints:

| run | best checkpoints (in-spec hard / brushes) | C |
|---|---|---|
| E | 1100: 3 / 0; 1000: 2 / 1 | 3 turns |
| Y | 100: 0 / 5; 700: 0 / 6 | 3 turns (4-20 m) |
| EY | 800: 0 / 4; 200: 0 / 5; 1000: 0 / 8 | 3 turns |
| EYS | 300: 0 / 4; 500: 1 / 1 | 3 turns |

- **Y (yaw_rate_bias + steering under load) did not fix C** (second failure after Robust4). With §58.5's line-hold result, this gallop cannot steer against a 10 kg / 23 cm off-centre load.
- **EYS (leg-to-leg contact termination at > 1 N) did not remove brushes** (0-7 per checkpoint). Likely the eval counts light touches the training threshold misses (not verified).
- Speed kept (EY / EYS ~7.75). No Robust5 checkpoint beats Robust3 1000.

### 59.4 Robust3 1000 across speeds (`motor_usage`, nominal motors)

| command | held | leg P+ | thigh on curve | calf on curve | 10 kg: held / thigh / calf on curve |
|---|---|---|---|---|---|
| 3 | 2.75 | 273 W | 0 % | 0 % | 2.68 / 0 / 0 (wheels only) |
| 4 | 4.19 | 428 W | 0 % | 0 % | 4.04 / 0 / 0 |
| 5 | 4.91 | 577 W | 8 % | 27 % | 4.93 / 9 / 37 |
| 6 | 6.35 | 670 W | 12 % | 32 % | 5.35 / 21 / 43 |
| 7 | 7.31 | 827 W | **46 %** | 47 % | 5.47 / 27 / 41 |

With nominal motors the saturation jumps between 6 and 7 m/s. Arpit's model did not load in `motor_usage` (no comparison).

### 59.5 All candidates in Deva's sweep (3 seeds, each at its deploy limit: ours 7.5, Arpit 5.5)

| model | passed | falls | stuck | brushes | C |
|---|---|---|---|---|---|
| **Robust3 1000** | **81/93** | **0** | **0** | **0** | 3 |
| S9 2700 | 80/93 | 1 | 0 | 0 | 3 |
| S6 1000 | 78/93 | 0 | 0 | 3 | 3 |
| Robust5 EYS 300 / EY 800 | 77/93 | 0 | 0 | 4 | 3 |
| S5 1499 | 77/93 | 4 | 0 | 0 | 3 |
| Q1 1300 | 75/93 | 2 | 1 | 3 | 3 |
| S4 1900 | 74/93 | 0 | 0 | 7 | 3 |
| S3 500 | 73/93 | 0 | 0 | 8 | 3 |
| **Arpit (official pass, 5.54)** | **73/93** | **0** | **1** | **5** | 3 |
| Q1 400 | 72/93 | 6 | 0 | 3 | 3 |

### 59.6 Arpit vs Robust3 1000, A + E at 10 seeds (71 runs)

| | Arpit at 5.5 | Robust3 1000 at 7.5 |
|---|---|---|
| passed | 52/71 | **67/71** |
| falls / stuck | 1 / 1 (both 10 cm blocks) | 3 / 0 (blocks ×2, mixed) |
| brushes | **17** | **1** |

- Both models fail occasionally on 10 cm blocks; 2 vs 3 in-spec failures is not a real difference at this sample size.
- Arpit passed the official check with this hidden fall rate and 17 brushes: the judge's current scenarios (8 per the judge) are milder than 10-seed Deva on blocks, or do not hit those cases.
- **On everything Deva measures, Robust3 1000 is at least at the level of the model that passed officially, and 2 m/s faster.**

### 59.7 First hardware-like ladder (Robust3 1000, 5.5 m/s, 1 seed, 8 runs)

Conditions (`scripts/hw_ladder_dhav1w.sh`): motors ×0.85 / ×0.90, latency 20-40 ms, kp ×0.3 within 0.05 rad of a joint limit, friction 0.5, 0 / 10 kg, flat / 6 cm uneven.

| | result |
|---|---|
| 10 kg, uneven, motors ×0.85 | **fell** at 14 m (trunk contact) |
| 0 kg, uneven | 0.02 s brush |
| calf margin min | **−0.088 rad** (past the calf stop) |
| derated time | 7.8 % |
| torque p95 (thigh, calf, of the reduced limit) | **1.00 / 1.00** |
| uneven run: legs / wheels saturated | 85 % / 98 % of the time; drift 26° / 37 m; dash 25.1 s |

- With weaker motors, latency and derating, this gait runs out of margin already at a 5.5 stick. One seed, one speed, and a deliberately harsh test (all three degradations at once): not yet a verdict. The fair reference is the same ladder on Arpit's model (running).
- The ladder inside `~/eval_all.sh` produced nothing twice: `scripts/hw_ladder_dhav1w.sh` came out of git without the execute bit (Windows git keeps no file mode), and the "Permission denied" was sent to /dev/null. Fix on the cluster: `chmod +x scripts/hw_ladder_dhav1w.sh`.

### 59.8 Teammates' branches (read 18 Nov, nothing run)

- **Arpit (`Arpit_MoE`, latest `ed241f3`):** MoE trot chain SprintTrotStride → LegClear → LegClearRobust → LegClearGait; top speed 5.3-5.5 m/s. Trains payload 10-25 kg (later 10-15 kg) with the whole-robot COM shift; heading hold unscaled plus yaw-rate kernel and barrier, 1 s yaw / lateral bias, off-direction; flight penalty for 3-4 wheels up and a non-diagonal-lift penalty; quadratic left-right `leg_pair_clearance` (0.22 m); `leg_torque_soft_limit` above 90 % of the motor curve; blocks / obstacles / drop 10-15 cm.
- **Deva (`deva-split-arch`, latest `914c70f`, `docs/split_vpies_architecture.md`):** split-head VPIES actor (wheel head takes vx up to 2.58 m/s, legs the rest), 50-frame history with short / long conv encoders, wheel feed-forward and soft wheel-speed limit, mirror. Phase 1 legs only (wheels locked) 2.9-3.4 m/s; Phase 2 model_1500: 4.96 m/s at a 5 command, no falls; gait-limited (no wheel down 42 %, rear calves at their speed limit); heading drift under payload still open. Next: stance-duty floor 0.4.

### 59.9 Decisions and open items

- **Submission candidate: Robust3 1000** (best in Deva's sweep, at least Arpit's level at 10 seeds). Deploy limit: open until the full hardware-like ladder (Robust3 1000 at 5.5-7.0, Arpit at 5.5) and the videos are read.
- **No more Robust runs on the stride3 gallop** (Robust3, 4, 5: speed, C, brushes and the terrain fall rate did not move).
- **HW gait (`CHANGES.md` §51) implemented, not trained.** Sprint8 B 1200 (planned trot donor) is not on the cluster; candidates: S9 2700 (descends from B 1200) after a diagonal-correlation check. Proposed before launch (not implemented): payload lane 10-15 kg, penalty on 3+ wheels up and non-diagonal lifts, left-right leg clearance, unscaled heading hold (from Arpit's branch).

### 59.10 Full hardware-like ladder: Robust3 1000 (5.5-7.0) vs Arpit (5.5), 3 seeds, 24 runs per limit

| model @ limit | falls | self-contact (duration) | stuck | calf margin min | torque p95 (thigh / calf) | derated time max | lateral max |
|---|---|---|---|---|---|---|---|
| Robust3 1000 @ 5.5 | 1 | 3 (0.01-0.02 s) | 0 | −0.088 | 1.00 / 1.00 | 8.9 % | 48 m |
| Robust3 1000 @ 6.0 | 4 | 0 | 0 | −0.084 | 1.00 / 1.00 | 25.2 % | 45 m |
| Robust3 1000 @ 6.5 | 1 | 2 (0.01 s) | 0 | −0.087 | 1.00 / 1.00 | 20.7 % | 76 m |
| Robust3 1000 @ 7.0 | 1 | 0 | 0 | −0.084 | 1.00 / 1.00 | 20.1 % | 56 m |
| **Arpit @ 5.5** (official pass) | **4** | **24 of 24 (0.3-1.8 s)** | **12** | −0.097 | 1.00 / 0.94 | 39.9 % | 199 m |

- **Every Robust3 1000 fall is on the 6 cm uneven track** (none of the 48 flat runs fell), most at 6-7 m from the start (seed 1 track, during the launch). With 10 kg on flat ground it finishes 100 m in 21.4-21.7 s at every limit.
- **Under the same conditions Arpit's officially passed model is clearly worse:** self-contact in every run (up to 1.8 s), 12 stuck runs, drift up to 199 m, 4 falls at its own 5.5 limit.
- **Neither model passes** the ladder's rule. Both press past the calf stop (−0.08 to −0.10 rad) and run at the (×0.85-0.90) torque limit; with all three degradations at once (weak motors, 20-40 ms, derating) the test is harsher than what separated the official pass from the fall. Used as a comparison, not as a pass / fail gate.
- Not monotonic in speed (6.0 has the most falls; 7.0 no worse than 5.5), as in Deva's sweep: the deploy limit does not buy safety for this gait.

**Decision:** submit Robust3 1000. It is better than Arpit's officially passed model in Deva's sweep (3 and 10 seeds) and in the hardware-like ladder, and 2 m/s faster. Deploy limit 7.5 (Deva-clean at 7.5 and 7.7; the ladder shows no gain from lowering it). The known weak spots for the next training (HW gait): the launch onto uneven ground with weak motors and latency, and riding the calf stop.

### 59.11 Hardware-like ladder on all candidates (96 runs each at 5.5-7.0; Arpit 24 runs at 5.5)

| model | Deva (3 seeds): passed / falls / stuck / brushes | ladder falls | ladder self-contact | worst calf margin |
|---|---|---|---|---|
| **Robust3 1000** | **81/93 / 0 / 0 / 0** | 7 | 5 (≤ 0.02 s) | −0.088 |
| Q1 1300 | 75/93 / 2 / 1 / 3 | **4** | **2** | −0.083 |
| S3 500 | 73/93 / 0 / 0 / 8 | 3 | 5 | −0.089 |
| S4 1900 | 74/93 / 0 / 0 / 7 | 3 | 7 | −0.111 |
| S9 2700 | 80/93 / 1 / 0 / 0 | 3 | 19 | −0.086 |
| Q1 400 | 72/93 / 6 / 0 / 3 | 5 | 7 | −0.089 |
| Robust5 EYS 300 | 77/93 / 0 / 0 / 4 | 7 | 10 | −0.088 |
| Robust5 EY 800 | 77/93 / 0 / 0 / 4 | 8 | 12 | −0.087 |
| S6 1000 | 78/93 / 0 / 0 / 3 | 9 | 14 | −0.090 |
| S5 1499 | 77/93 / 4 / 0 / 0 | 12 | 9 | −0.092 |
| **Arpit** (24 runs only) | 73/93 / 0 / 1 / 5 | 4 (of 24) | **24 (of 24)** | −0.097 |

- No model passes; every one (Arpit included) runs at the torque limit (p95 1.00) and past the calf stop under derating. Under nominal motors the same checkpoints stay inside the stop, so the derating itself (kp ×0.3 at the stop) lets the calf overshoot: a property of the test as much as of the policies.
- Ladder falls are 3-12 per 96 runs for every model; with numbers this small, differences of 2-4 falls are not significant. Per run, Arpit at his own 5.5 limit falls as often as the worst of ours and self-collides in every run.
- No checkpoint beats Robust3 1000 on both evals: Q1 1300 has fewer ladder falls but 2 falls, 1 stuck and 3 brushes in Deva's sweep; S3 500 / S4 1900 are clean of falls in Deva but brush 7-8 times.
- **Decision unchanged: Robust3 1000 at 7.5.**

## 60. Estimator probe on Robust3 1000: which estimator heads the actor's inputs support (20 Nov)

Code: `CHANGES.md` §54. Question (before the from-scratch run planned on 20 Nov: payload head, 50-frame actor, minimum-stance trot): can an estimator head recover the payload, the wheel contacts, the wheel heights and the ground under the robot from the actor's own inputs, and does a 50-frame history beat 12 frames? No policy was trained.

### 60.1 Setup

- Donor: Robust3 `model_1000` (`submission/final.pt`, 12-frame actor, gallop) in `xTerra-Mjlab-Velocity-EstimatorProbeRobust3-Dhav1w-Phase3`: actor noise on as in training; payload 0-10 kg on every reset with the whole-robot COM box (±7 cm x / y, 0..+14 cm z; 15 % empty, 30 % corners); Robust3's training terrain, every env on a random row (0-19); commands 0-7.5 m/s forward (half straight, vy ±0.3, wz ±0.5, 5 % standing, resampled 3-6 s); 20 s episodes.
- Recorded (cluster GPU 0, `scripts/estimator_probe.sh`): training set seed 0, 1024 envs × 60 s; test set seed 1, 256 envs × 60 s (72,133 samples, 193 falls, 605 time-outs, mean vx 2.78 m/s). One sample every 0.2 s per env, only once the 50-frame history lies inside the current episode (≥ 1 s after a reset). Split 259,859 train / 28,769 validation (held-out envs) / 72,133 test (other seed, other rollouts). About 800 payload episodes in the test set.
- Regressors on the last h frames: `ridge12` (linear), `mlp12`, `mlp50` (h×60 → 512 → 256 → 18, ELU).
- Pass rule, set before the run: R2 > 0.7; wheel contact balanced accuracy > 0.9. COM scored on loaded samples (≥ 2 kg).
- Cluster notes: the home quota (320 GB, shared account) was full, so the recordings went to `/tmp/$USER/estimator_probe/` (only `fit/` and the logs copied to `analysis/estimator_probe/robust3_1000/`); `xterra_loco` is not installed in `dhav`, so the scripts need `PYTHONPATH=$PWD` (fixed in the scripts afterwards).

### 60.2 Results (test set)

| head | ridge12 | mlp12 | mlp50 | verdict |
|---|---|---|---|---|
| velocity vx (positive control) | 0.95 | **0.98** | 0.98 | PASS |
| velocity vy | 0.54 | **0.85** | 0.82 | PASS |
| payload mass | 0.61 | 0.89 | **0.94** | PASS |
| payload COM x (loaded) | 0.80 | 0.94 | **0.96** | PASS |
| payload COM y (loaded) | 0.95 | 0.98 | **0.99** | PASS |
| payload COM z (loaded) | −0.05 | 0.45 | 0.50 | FAIL |
| wheel contact (balanced accuracy) | 0.87 | **0.91** | 0.88 | PASS (barely) |
| wheel height | 0.80 | **0.90** | 0.88 | PASS |
| ground slope forward | 0.50 | 0.76 | **0.77** | PASS (borderline) |
| ground slope sideways | 0.21 | 0.44 | 0.48 | FAIL |
| ground roughness | 0.26 | 0.68 | 0.68 | FAIL |

Breakdown, best model per head (R2 within each subset; contact: balanced accuracy):

| head | all | rolling (vx < 3.4) | legged (vx ≥ 3.4) | < 3 s after reset | later | flat | not flat |
|---|---|---|---|---|---|---|---|
| velocity vx (mlp12) | 0.98 | 0.97 | 0.89 | 0.98 | 0.98 | 0.98 | 0.99 |
| velocity vy (mlp12) | 0.85 | 0.82 | 0.86 | 0.85 | 0.85 | 0.85 | 0.84 |
| payload mass (mlp50) | 0.94 | 0.95 | 0.93 | 0.94 | 0.94 | 0.93 | 0.94 |
| payload COM x (mlp50) | 0.96 | 0.96 | 0.97 | 0.96 | 0.96 | 0.96 | 0.96 |
| payload COM y (mlp50) | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| payload COM z (mlp50) | 0.50 | 0.35 | 0.72 | 0.50 | 0.50 | 0.47 | 0.51 |
| wheel contact (mlp12) | 0.91 | 0.86 | 0.93 | 0.92 | 0.90 | 0.91 | 0.91 |
| wheel height (mlp12) | 0.90 | 0.84 | 0.89 | 0.92 | 0.89 | 0.89 | 0.90 |
| ground slope forward (mlp50) | 0.77 | 0.81 | 0.63 | 0.84 | 0.75 | 0.75 | 0.77 |
| ground slope sideways (mlp50) | 0.48 | 0.54 | 0.35 | 0.22 | 0.49 | 0.56 | 0.45 |
| ground roughness (mlp50) | 0.68 | 0.70 | 0.62 | 0.70 | 0.68 | 0.71 | 0.67 |

### 60.3 What it shows

1. **The payload is in the actor's inputs.** Mass and the whole-robot COM x / y are recovered at R2 0.93-0.99 in every subset, already from 12 frames (mlp12: 0.89 / 0.94 / 0.98). COM z is not (0.50; 0.72 only at legged speed).
2. **The off-centre payload turn (group C, §58) is not a sensing problem.** COM y reads 0.99 while rolling (vx < 3.4), where this policy does not circle (the yaw bias starts with the gallop, §58.3): the sideways shift is read from how the load spreads over the legs, not from the drift it causes. With §58.5 (a line-holding driver's corrective yaw command is not followed under the load), the cause is the gait's steering authority under asymmetric load. A payload head alone is unlikely to fix C.
3. **The estimate is available within about a second.** Samples 1-3 s after a reset score the same as later ones.
4. **50 frames add little over 12:** mass +0.05, COM x +0.02, COM y +0.01; contact and wheel height are slightly worse. A linear model is not enough (mass 0.61): a head has to be a small MLP.
5. **Terrain under the robot only partly.** Wheel height (0.90) and contact (0.93 at legged speed; 0.86 while rolling, where lift-offs are rare) pass; forward slope passes overall but drops to 0.63 at speed; sideways slope and roughness fail.
6. Velocity, the positive control, behaves as expected (vx 0.98; 0.89 at legged speed).

Limits: one donor (the gallop); a trot donor (sprint8 B `model_1200`, not on the PC or the cluster) would show whether a gait with more stance gives the same or a clearer signal. These are offline regressors on recorded data, not a head trained inside PPO.

### 60.4 Consequence for the from-scratch plan

| idea | verdict |
|---|---|
| payload head (mass, COM x / y) | keep: the information is there |
| payload COM z | leave out |
| 50-frame history | drop for Step 1: at most +0.05; keeps the actor a plain MLP (no non-MLP export) |
| contact / wheel-height head | usable at speed; optional |
| ground slope / roughness head | leave out |
| fix for the group C turn | the gait (steering authority under load), not sensing |

Revised Step 1 grid (12-frame actors, from scratch): factor 1 = payload head off / on; factor 2 = the current reward set vs the minimum-stance trot with a linear yaw-bias penalty (replaces 12 vs 50 frames).
