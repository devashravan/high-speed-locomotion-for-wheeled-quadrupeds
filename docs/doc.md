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
