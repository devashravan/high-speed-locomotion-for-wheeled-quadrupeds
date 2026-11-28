# Session log: MoE stages M.23 to M.35 (2026-11-25 → 2026-11-28)

Work log of one long Claude Code session on branch `Arpit_MoE`. Read it to pick up the work from another
session or account. The side chats started from this session are in
[`2026-11-25_to_28_side_sessions.md`](2026-11-25_to_28_side_sessions.md).

The detailed design rationale, tables and numbers are in `MOE_IMPLEMENTATION_REPORT.md` (sections M.23–M.35).
This log is the map: what was asked, what was built, which commit holds it, what was measured, and what is still open.

---

## 0. Where things stand (read this first)

| Item | State |
|---|---|
| Goal | Flat 100 m dash peak **> 6 m/s**; uneven ground and obstacles stable at **~5.5–5.75 m/s**; yaw and lateral tracking no worse; a little robustness may go for speed, not much |
| Running now | **csw_sprint6** (M.35), run `2026-11-27_23-32-51_csw_sprint6` on the server, resumed from csw_sprint `model_10000`, 2500 iterations (to ~12500) |
| Best checkpoints so far (measured motor curve, 93 cases) | csw_sprint_10800: 85/93, 0 falls, 19.01 s (best balanced). csw_sprint_10000: 83/93, 18.94 s, 5.49 held / 5.64 peak (fastest). only_stride_9299: 89/93, E 18/18, 20.36 s (most robust) |
| Submission folder | Still the starter example; nothing submitted from this line yet |
| Last commit | `4f54395` (M.35 csw_sprint6), pushed to `origin/Arpit_MoE` |
| Uncommitted on purpose | `runs/` (local checkpoint copies, ~57 MB), `server_scripts/` (copy of the server's `scripts/`), `scripts/sim2sim_mujoco_dhav1w.py` (crash fix and quiet default, made in a side chat) |

**Next steps:**
1. Check csw_sprint6 on TensorBoard around iteration 10800–11000:
   - The uneven and bars caps should keep rising.
   - `motor_heat` should level off. Below about −0.1 means the derating guard is holding the wheels back.
   - Knee overspeed (`calf_over_no_load`) should not keep growing; it was −0.54 against −0.41 at 240 iterations.
   - The fleet speed cap should pass 6.3–6.4.
2. Sweep csw_sprint6 checkpoints on the **measured** curve (`run_sweeps_m32.sh` pattern, section 6) and rank with
   `rank_sweeps.py --max-payload 10 --max-knee 99`.
3. Finish or re-copy the incomplete tier-2 sweep: only_stride 8900/9100, clear_cont_7400 and only_drive_7800 are
   partial, and only_stack, only_terrain, csw_drive and csw_both_robust are missing locally.
4. Ask xTerra:
   - Is the knee 12.15 rad/s rule checked on peaks?
   - How does their simulator treat a motor above its zero-torque speed?
   - What is the exact derating rule?
5. Before any submission:
   - Fix `deploy.yaml` velocity limits to the trained range; `deploy.yaml` holds the resume-time start ranges.
   - Submit the `_jit.pt` file, because the MoE actor is not a plain MLP.

---

## 1. Environment and workflow facts

### Local machine (no GPU)
- **CPU venv:** `~/.venvs/dhav-cpu`.
  - Python 3.12 and CPU torch.
  - Pinned stack: `mujoco==3.10.0`, `mujoco-warp==3.10.0.3`, `warp-lang==1.15.0`, `mjlab==1.5.3`, `rsl-rl-lib==5.4.0`.
  - The repo is installed with `pip install -e . --no-deps`.
- **Always prefix with `env -u PYTHONPATH`:** the shell loads ROS Humble, whose Python path breaks the venv.
- **Tests:**
  ```bash
  env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ~/.venvs/dhav-cpu/bin/python -m pytest tests/test_m35_sprint_six.py -q
  ```
  The full stage suite last gave 85 passed, 4 skipped. The skips need `model_4400`.
- **Fixed while setting up:**
  - `OSError: libmujoco.so.3.10.0`: `mujoco-core` 4.0.1, pulled in by mjviser, overlaid mujoco. Uninstall `mujoco-core mujoco`, then reinstall `mujoco==3.10.0`.
  - There is no `python` on PATH locally: use `python3` or the venv path.

### Server
- `vineet51005@192.168.104.73`, repo at `~/arpit-hsl`, conda env `dhav`.
- **Disk quota:** ~308 GB. The user can only delete inside their own directory.
- **Stage training:**
  - Every stage is launched through `scripts/mjlab/queue_stages.sh`: `--resume`, `--learning_rate 1e-5`, 2500 iterations, experiment `mjlab/dhav1w_moe_speed_unlock_scratch`.
  - Logs go to `logs/him_rsl_rl/mjlab/dhav1w/moe_speed_unlock_scratch/phase1/<TS>_<stage>/`.
  ```bash
  cd ~/arpit-hsl && conda activate dhav && git pull && DEVICE=cuda:1 nohup scripts/mjlab/queue_stages.sh csw_sprint6 > csw_sprint6.log 2>&1 &
  ```
  - Stages that resume Clear need `CLEAR_RUN=2026-11-25_04-24-57_clear`. Without it the script exits 2.
  - Override the resume source with `SPEED_RUN`/`SPEED_CKPT` (csw_sprint) or `SPRINT_RUN`/`SPRINT_CKPT` (csw_sprint6).
  - `DRY_RUN=1` prints the command without running it.
- **TensorBoard on the server:**
  ```bash
  nohup tensorboard --logdir logs/him_rsl_rl/mjlab/dhav1w/moe_speed_unlock_scratch/phase1 --port 3311 --host localhost > tensorboard.log 2>&1 &
  ```
- **Tunnel from the local machine.** Then open http://localhost:3311.
  ```bash
  ssh -N -L 3311:localhost:3311 vineet51005@192.168.104.73
  ```
- **Bash `event not found`** in grep patterns with `!`: use single quotes.
- **`Permission denied`** on `eval_scenario_dhav1w.sh`: `chmod +x`.

### Evaluation (scenario sweep)
- **The sweep is the selection criterion, not training reward.**
  - It runs 114 cases.
  - The server evaluator ignores `SWEEP_PAYLOADS`. Rank on the judge's 93-case set with `rank_sweeps.py --max-payload 10`.
- **Two passes per checkpoint:**
  - Heading hold `line` only on uneven ground and obstacles: `A/dash_uneven`, group E, `H/stack_uneven`, `H/stack_bars`.
  - Hold off on the flat dashes and everything else.
- **Deploy file:** `deploy_vx6p0.yaml` (forward limit 6 m/s), made by `scripts/make_sweep_deploy.py <deploy.yaml> --out <dst>`.
- **Since M.33, always use `--actuator-model measured`:** xTerra's measured leg curve, the one training uses.
  - On the measured curve, hip and thigh reach zero torque at 24.3 rad/s and the knee at 12.15 rad/s, with a 38.7 N·m plateau.
  - The old deploy-file DC model (hip/thigh 19.03, knee 9.52 rad/s) gave misleading results, e.g. the "Kp ×1.2 is faster" artefact.
- **Copy results back** without the large time series:
  ```bash
  cd ~/high-speed-locomotion-for-wheeled-quadrupeds && rsync -avz --exclude 'timeseries.npz' vineet51005@192.168.104.73:~/arpit-hsl/analysis/scenario_sweep_dhav1w/stages_measured analysis/scenario_sweep_dhav1w/
  ```

---

## 2. Model lineage (which checkpoint each stage resumed)

```
tile40_lat12_abscaps_settle (M.20)  model_4400
 └─ clear (M.22; ran 4400 → 6899)
     └─ clear model_6800   ◄── base of every M.24–M.30 stage (parallel branches, none built on another)
         ├─ clear_cont (control), clear_gap                      M.24
         ├─ csw, csw_gap, csw_speed, csw_both, csw_both_robust   M.25
         ├─ only_wheel / stride / barrier / stack / terrain / track   M.26 single-change
         ├─ only_drive, csw_drive                                M.27
         │
         └─ csw_speed model_8800                (run 2026-11-26_14-47-15_csw_speed)
             └─ csw_sprint  M.31 (8800 → 11299) (run 2026-11-27_03-21-33_csw_sprint)
                 └─ csw_sprint model_10000
                     └─ csw_sprint6  M.35       (run 2026-11-27_23-32-51_csw_sprint6, running)
```

- There is **no "csw_both_6800"**: 6800 is the Clear checkpoint itself.
- csw_both's swept checkpoints are 8800, 9200 and 9299.
- The resume map is in `scripts/mjlab/queue_stages.sh:98-105`.

**Server run folders** (under `.../moe_speed_unlock_scratch/phase1/`):

| Stage | Run folder |
|---|---|
| clear | `2026-11-25_04-24-57_clear` |
| csw_both | `2026-11-26_05-51-41_csw_both` |
| clear_cont | `2026-11-26_05-51-59_clear_cont` |
| only_barrier | `2026-11-26_10-08-16_only_barrier` |
| only_wheel | `2026-11-26_10-28-46_only_wheel` |
| csw_gap | `2026-11-26_14-24-10_csw_gap` |
| csw_speed | `2026-11-26_14-47-15_csw_speed` |
| only_drive | `2026-11-26_18-58-41_only_drive` |
| csw | `2026-11-26_19-12-44_csw` |
| only_stride | `2026-11-26_19-36-31_only_stride` |
| only_stack | `2026-11-26_23-49-26_only_stack` |
| only_terrain | `2026-11-26_23-52-06_only_terrain` |
| csw_drive | `2026-11-27_01-54-48_csw_drive` |
| csw_sprint | `2026-11-27_03-21-33_csw_sprint` |
| only_track | `2026-11-27_04-02-02_only_track` |
| csw_both_robust | `2026-11-27_04-20-16_csw_both_robust` |
| csw_sprint6 | `2026-11-27_23-32-51_csw_sprint6` |

The full task name of every stage is
`xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlockTile40PrivLat12AbsCaps<Suffix>H12BlendXml-Dhav1w-Phase1`.
For example, the suffix is `ClearStackWheelSpeedSprintSix` for csw_sprint6. The `TASK` map in `queue_stages.sh`
lists the suffix of each stage name.

---

## 3. Chronological log

### Day 1: 2026-11-25 (evening)

**3.1 Onboarding.** Read CLAUDE.md, `MOE_IMPLEMENTATION_REPORT.md` (M.1–M.22) and the `Arpit_MoE` history.
- **MoE actor:**
  - 2 experts [512, 256, 128] ELU, dense routing, gate [128, 64].
  - Velocity estimator.
  - 12-frame history (720 inputs).
  - JIT export.
- **PPO chain:** `MoePPO → MoeRoutePPO → MoeStdSchedulePPO → MoeWheelMeanPPO`.

**3.2 Findings → next stage; eval results pushed** (commit `994638a`).
- Read `Findings_and_suggestions.md` and `REPORT_stage_analysis.md`.
- Added the stage 1–4 sweep results as M.23. Clear was the best stage: clear_6800 at 85/93 and 19.36 s.
- **Checkpoint chosen for all next stages: Clear `model_6800`.** `clear_6000` (87/93, slower) is the alternative.

**3.3 ClearGap stage (M.24)**, on the user's request to test on CPU.
- Built the CPU venv (section 1).
- `cylinder_pair_clearance` and `wheel_pair_clearance` in `mdp/rewards.py`: an exact same-side wheel-cylinder gap, with tilt padding.
  - Validated against `mj_geomDistance`: correlation 0.991, no under-charge.
  - `tests/test_clear_gap.py`: 10 tests. CPU smoke training passed.
- `export_final.py --check` can't check 12-frame policies: it tries widths 360, 270 and 60 only. Verified the JIT directly instead.
- ClearGap was later superseded by the Gap part of M.25 and never trained alone.

**3.4 The user's design request for parallel stages.** The user asked for:
- a clearance stage, a speed stage and a stage with both, with the stack obstacle curriculum in all three;
- potholes in the uneven terrain;
- self-contact prevention on obstacles;
- wheels ≤ 40–41 rad/s, with propulsion above that coming from the legs (judges derate motors that demand more torque at max speed);
- better tracking.

Built **M.25 ClearStackWheel** (commits `9786e99`, `100bb4d`):
- **Terrains:**
  - `xterra_loco/mjlab/terrains/bar_terrains.py` (`BoxBarRingsTerrainCfg`): concentric bar rings, 3 → 15 cm.
  - `pothole_terrains.py` (`HfPerlinPotholeTerrainCfg`): Perlin bumps on a deck with pits, deck to 12 cm.
- **Stack curriculum** (`mdp/curriculums.py: stack_scale`, `stack_levels`):
  - stacked payload, push, friction and latency on 30% of envs;
  - Wilson-bound promote/demote.
  - Hooks are in `mdp/domain_randomization.py`.
- **Wheel headroom:** target 39 rad/s, band 37–40, idle-spin and torque-at-speed terms, command excess on the raw action, and a 300-iteration ramp.
- **Tracking:** one-sided terms, `track_lin_vel_x_overshoot` and `track_lin_vel_x_shortfall`.
- **Gap:** clearance barriers plus `wheel_calf_clearance`.
- **Speed:** a thigh-driven stride: `touchdown_reach`, `swing_negative_work`, `touchdown_rim_match`.
- Variants: `csw`, `csw_gap`, `csw_speed`, `csw_both`, `csw_both_robust`.

**3.5 Calf, stride and front_touchdown_ahead.**
- The user cited `phase2_split_vpies_progress.md`:
  - The 7.8 m/s reference model drives the stride with the thigh: 60° swing, 13 rad/s, lands 23 cm ahead of the hip, with a 28% longer stride.
  - Asked to take the idea without copying it exactly, and to keep a minimum leg-pair distance.
- Added the reach/stride terms with a clearance guard; the report file was committed.

**3.6 Single-change stages (M.26, commit `5bcf095`).**
- One stage per M.25 change against the `clear_cont` control, plus the all-in stage, for attribution:
  - `only_wheel`, `only_stride`, `only_barrier`, `only_stack`, `only_terrain`, `only_track`.
- 14 stages in total at that point.
- **Launched on cuda:0 and cuda:3 as two queues:**
  ```bash
  CLEAR_RUN=2026-11-25_04-24-57_clear DEVICE=cuda:0 nohup scripts/mjlab/queue_stages.sh csw_both only_wheel csw_speed only_stride only_terrain csw_both_robust > queue_gpu0.log 2>&1 &
  CLEAR_RUN=2026-11-25_04-24-57_clear DEVICE=cuda:3 nohup scripts/mjlab/queue_stages.sh clear_cont only_barrier csw_gap csw only_stack only_track > queue_gpu3.log 2>&1 &
  ```

### Day 2: 2026-11-26

**3.7 TensorBoard analysis** of the morning stages (4 done, 2 running, the rest queued), then sweep commands.
- Sweep scripts `run_sweeps_m25.sh` / `run_sweeps_m28.sh`: 2-pass, heading hold as in section 1, payload ≤ 10 kg.
- Cleanup commands for old logs were given in a side chat (see the side-session log).

**3.8 Drive stage (M.27, commit `29f1c69`).**
- The user asked for:
  - a stage where the thigh drives the stride, the knee is not crouched, and the wheel pushes forward;
  - research-grounded strong weights;
  - equal load across legs and motors;
  - the knee not straightening either.
- **Built `only_drive` (ClearDrive) and `csw_drive`:**
  - `stance_knee_band` [−1.45, −1.15] rad;
  - `stance_thigh_sweep`;
  - `stance_wheel_drive`;
  - `leg_load_balance` (EMA of torque use², coefficient of variation per joint type);
  - knee overspeed weight ×3 (−15 → −45);
  - front landing band 0–5 cm (`front_touchdown_overreach`): rith-run evidence showed landing beyond ~4–5 cm stalls the sweep.
- **References:** HOUND (Shin et al. 2023), Cheetah 2 bounding (Park et al. 2017), Bjelonic et al. (RA-L 2019/2020) and the spring-mass model.
- **Runner fix:** terrain levels were reset to row 0 when a column was added. `_remap_levels_by_name` in `rl/runner.py` now keeps levels by column name on resume.
- Launched on cuda:1:
  ```bash
  CLEAR_RUN=2026-11-25_04-24-57_clear DEVICE=cuda:1 nohup scripts/mjlab/queue_stages.sh only_drive csw_drive > queue_gpu1.log 2>&1 &
  ```

**3.9 M.28 sweep** (11 checkpoints, deploy-file motor model; commit `302c11c`):
- **csw_both_9200: 87/93**, 1 fall, E 17/18, H 4/9. Wheel time above 40 rad/s fell from 60% to 0%. Dash 19.89 s against 19.36.
- clear_cont degrades with more training: 85 → 74 passes, self-collisions 5 → 18.
- The barrier alone is slow (20.95 s).
- `rank_sweeps.py --constrained` added: pass ≥ 83, self-collisions ≤ 8, falls ≤ 6, knee runs ≤ 16. Its pick was clear_6800.
- On user feedback, M.27 was revised:
  - `calf_envelope` dropped (it hurt the stride);
  - stronger wheel terms;
  - knee band kept.
- Report summary updated (commit `f8175b6`).

**3.10 M.29 sweep of csw_gap and csw_speed** (commit `7fbd00f`):
- **csw_speed_8800: 87/93, 19.34 s, 5 self-collision runs**: the best checkpoint of the line at that time.
- csw_gap_8400: 85/93; csw_gap_9000: 5.38 m/s held, 19.27 s.
- The stride terms carry M.25; the barrier alone hurts.
- The user asked what in csw_speed made obstacles good. Answer: the stride terms (the thigh-driven stroke and the reach band).

**3.11 only_drive sweep (M.30):** only_drive_7800 at 86/93, 20.35 s. The drive restrictions cut the leg push.

**3.12 Thigh usage and the motor curve.**
- The user corrected the thigh no-load speed: 24.3 rad/s on the organisers' curve, not 19.
- Re-analysis: the thighs use only ~40% of 24.3 rad/s. Speed is held back by pay versus effort, not by the motors.

**3.13 Research-grounded speed stage csw_sprint (M.31, commit `5ef03a8`).**
- The user asked for a paper-based design ("instead of implementing acc. to random guess"), a 2 s speed-exam settle above 5 m/s, and an acceleration reward.
- **Findings:**
  - The exam already waits 2 s (`band_settle_s`).
  - It already pays acceleration (`track_lin_vel_x_transient`, `min_accel_frac`).
  - The limiter is a steady ~0.7 m/s shortfall at the cap.
- **Built csw_sprint on csw_speed `model_8800`:**
  - A10's `sprint_top_speed`: `min(vx, cmd) − 5`, clamped to [0, 2], weight +2, on commands ≥ 5 m/s.
  - Five effort penalties halved from 4.5 to 5.5 m/s (`speed_relaxed`).
  - `front_thigh_back_stop` (`joint_past_default`, 25° past default, weight −10).
  - Sources: split-VPIES A9/A10 (5.91 → 6.09 m/s) and HOUND (clip the actuator limit, don't penalise it).
  - Swing-braking penalty not raised: A8b showed that shortens the stroke.
- Launched:
  ```bash
  DEVICE=cuda:1 nohup scripts/mjlab/queue_stages.sh csw_sprint > csw_sprint.log 2>&1 &
  ```

### Day 3: 2026-11-27

**3.14 TensorBoard of the single-change stages and csw_sprint (M.32).**
- Once terrain rows were kept on resume, **the uneven (pothole) and bars speed caps collapsed to 1 m/s** in csw, only_terrain, csw_drive and csw_both_robust.
  - Cause: training heights (bars to 15 cm, bumps and potholes to 12 cm) are above the judge's ~10 cm.
- The drive and robust stages lost speed (sprint-lane speed 3.48–3.49 against 3.83).
- Last-400-iteration table, also pasted in a side chat:

| Run | Terrain lvl | Self-coll. | Falls | Sprint m/s | Stroke | Knee | Cap | Err@cap | Reward |
|---|---|---|---|---|---|---|---|---|---|
| clear_cont | 13.5 | 0.71 | 0.13 | 3.83 | 0.21 | −0.16 | 6.30 | 0.65 | 84.8 |
| only_stride | 13.3 | 0.50 | 0.10 | 3.72 | 0.19 | −0.18 | 6.17 | 0.90 | 85.0 |
| only_track | 13.2 | 0.71 | 0.09 | 3.82 | 0.22 | −0.18 | 6.30 | 0.76 | 83.5 |
| only_stack | 13.5 | 0.71 | 0.14 | 3.76 | 0.22 | −0.29 | 6.20 | 0.69 | 76.6 |
| only_terrain | 13.7 | 0.61 | 0.13 | 3.81 | 0.14 | −0.14 | 6.20 | 0.78 | 80.7 |
| csw | 14.0 | 0.84 | 0.15 | 3.63 | 0.17 | −0.30 | 6.16 | 0.68 | 71.6 |
| csw_drive | 14.0 | 0.67 | 0.15 | 3.48 | 0.08 | −0.64 | 5.80 | 0.88 | 48.5 |
| csw_both_robust | 14.1 | 0.69 | 0.16 | 3.49 | 0.15 | −0.30 | 5.80 | 0.86 | 57.4 |
| csw_sprint | 12.8 | 0.73 | 0.13 | 3.78 | 0.24 | −0.37 | 6.40 | – | – |

"Sprint m/s" is the mean forward speed on sprint-lane commands (`sprint_v_sum / sprint_cnt`), not top speed.

**3.15 Attitude penalties (M.34).**
- The user asked whether the large pitch/roll/yaw penalties cost speed. They don't: about 0.06/s at sprint against about 4/s of speed income.
- Nose-up pitch is a consequence of pushing harder, not a cause of speed (side chat, correlation analysis).

**3.16 Measured-curve sweep (M.33),** `run_sweeps_m32.sh` (section 6), 93-case set:

| Checkpoint | Pass | Self-coll. | Falls | E | H | Flat dash | Held / peak | Uneven dash | Wheel >40 | Knee median / max |
|---|---|---|---|---|---|---|---|---|---|---|
| **csw_sprint_10800** | **85** | 8 | **0** | 15 | 4 | 19.01 s | 5.47 / 5.60 | 23.14 s | 0% | 14.5 / 19.1 |
| **csw_sprint_10000** | 83 | 8 | 2 | 12 | **5** | **18.94 s** | **5.49 / 5.64** | 23.43 s | 0% | 15.4 / 19.3 |
| csw_sprint_10200 | 83 | 9 | 2 | 13 | 4 | 19.40 s | 5.35 / 5.47 | 22.86 s | 0% | 14.9 / 18.8 |
| csw_sprint_11299 | 81 | 12 | 0 | 12 | 3 | 19.14 s | 5.40 / 5.57 | 23.20 s | 0% | 14.9 / 20.3 |
| csw_speed_8800 | 81 | 10 | 3 | 12 | 4 | 19.27 s | 5.38 / 5.55 | 23.70 s | 0% | 14.7 / 19.8 |
| clear_6800 | 80 | 13 | 3 | 11 | 3 | 19.10 s | 5.38 / 5.55 | 23.03 s | 56% | 16.1 / 20.8 |
| csw_both_9200 | 83 | 10 | 1 | 14 | 3 | 19.67 s | 5.24 / 5.40 | 24.03 s | 0% | 15.0 / 19.4 |
| **only_stride_9299** | **89** | **4** | 3 | **18** | 5 | 20.36 s | 5.09 / 5.24 | 24.13 s | 65% | 14.9 / 18.5 |
| only_track 8800 / 9299 | 82 / 81 | 11 / 12 | 2 / 2 | 13 / 12 | 3 | 19.18 / 19.11 s | 5.38–5.39 | 23.6 / 23.2 s | 56 / 53% | 14.6 / 19.8–21.3 |
| csw 7800 / 9299 | 86 / 77 | 7 / 16 | 0 / 4 | 17 / 8 | 3 | 22.45 / 20.26 s | 4.54 / 5.10 | 27.2 / 24.1 s | 0% | 13.8–14.4 / 18.7–20.5 |

- **Self-collisions are higher for every checkpoint than on the deploy-file model** (clear_6800: 13 against 5), because the legs are stronger on the measured curve. Compare checkpoints only within one motor model.
- **Knee overspeed is a motor-model property:**
  - Every checkpoint exceeds 12.15 rad/s in 33–35 of 93 runs: all of E and H.
  - It comes from impact back-driving on landings.
  - `rank_sweeps.py` now uses threshold 1.0 for measured runs (`knee_frac`) and warns when sweeps on different actuator models are mixed. Select with `--max-knee 99`.
  - "Knee median" in the table is the median among the runs over 12.15, not over all runs.
- **Lateral error regressed in csw_sprint:** vy rms 0.088–0.116 against csw_speed's 0.040.
- only_stride_9299 is the most robust, but its wheels sit at their torque limit 99% of the time.

**3.17 Derating (M.34 → M.35).**
- The organisers derate motors asked for more than they can give; the exact rule is unknown. The user's instruction: "keep a safe margin and build the rewards accordingly".
- **Two mechanisms:**
  1. A speed-dependent torque limit (back-EMF): already a clip in sim.
  2. Thermal I²t foldback: sustained saturation heats the motor, and the drive then lowers its current limit.
- Brief saturation is harmless. Sustained saturation is what to avoid.
- Report M.32–M.34 committed (`a1c7ee4`).

**3.18 csw_sprint6 (M.35, commit `4f54395`)** on csw_sprint `model_10000`.
- The user asked for only_stride's robustness on csw_sprint's speed, more speed (flat dash > 6 m/s), uneven ground and obstacles at ~5.5–5.75 m/s, and no worse yaw or lateral tracking.
- **Changes** (`…clear_stack_wheel_speed_sprint_six_h12_env_cfg.py`):
  1. **Judge-margin terrain:**
     - Bars 3–15 → 3–12 cm.
     - Uneven bumps 2–12 → 2–10 cm and pothole deck 0–12 → 0–10 cm: the judge's heights plus 20–25%.
     - This stops the collapse of the uneven and bars caps. csw_sprint already carries the stride terms.
  2. **Sprint lane from 5 m/s:** `sprint_range` 3.5 → 5.0. Every sprint-lane command is now inside the `sprint_top_speed` pay band; before, ~40% were below it.
  3. **`motor_heat` derating guard** (`mdp/rewards.py`), weight −1, on all 16 motors:
     - It tracks a 2 s exponential mean of the squared torque use against what the motor can give at its speed.
     - It charges above a sustained RMS use of 71% (`safe` 0.5).
     - A motor pinned at its limit costs 1/s, what +0.5 m/s of top speed earns, so speed can't be bought by pinning a motor.
  4. **Runner:** `_CURRICULUM_PREFIXES = ("_xt_speed", "_xt_stack")`, so the stack curriculum level survives a resume.
- Tests: `tests/test_m35_sprint_six.py`, 9 passed.
- **Launch:**
  - Three copies were started by mistake; the user stopped two. The survivor is `2026-11-27_23-32-51_csw_sprint6`.
  ```bash
  cd ~/arpit-hsl && conda activate dhav && git pull && DEVICE=cuda:1 nohup scripts/mjlab/queue_stages.sh csw_sprint6 > csw_sprint6.log 2>&1 &
  ```

**3.19 csw_sprint6 TensorBoard, first ~240 iterations** (against csw_sprint at the same iterations).
- **The speed cap started at 6.2, not 6.4.** 6.2 was csw_sprint's cap at iteration 10000; csw_sprint reached 6.4 only at 10076. The curriculum state is saved with each checkpoint.
- csw_sprint6 rose 6.2 → 6.3 by 10035.

| | csw_sprint6 (10180–10245) | csw_sprint (same) |
|---|---|---|
| Error at cap (needs < 0.63 to raise) | 0.71 (0.61 earlier) | 0.86 |
| Acceleration after a step | 4.4 m/s² | 4.3 |
| `sprint_top_speed` | 0.021 | 0.015 |
| Uneven cap | **5.25, holding** | 5.0, falling (to 3.8) |
| Bars cap | **1.25, off the floor** | 1.0 |
| Bars / obstacles fall rate | 0.18 / 0.28 | 0.11 / 0.23 |
| Self-collision | 0.62 | 0.54 |
| Falls | 0.13 | 0.15 |
| Knee overspeed (`calf_over_no_load`) | **−0.54** | −0.41 |
| `motor_heat` | −0.017, climbing | – |
| `wheel_speed_band` | −0.025 | −0.013 |
| `track_lin_vel_y` / `track_ang_vel_z` | 1.49 / 0.85 | 1.50 / 0.87 |

- **Verdict:** healthy so far.
  - The terrain fix works.
  - More robot-time earns the top-speed pay.
  - Yaw and lateral tracking are unchanged.
- **Watch:** knee overspeed, `motor_heat` and the wheel band growing, and self-collisions.
- Too early to judge speed. Recheck at 10800–11000.

---

## 4. Code added in this session (all committed unless noted)

| File | What |
|---|---|
| `xterra_loco/mjlab/terrains/bar_terrains.py` | `BoxBarRingsTerrainCfg` |
| `xterra_loco/mjlab/terrains/pothole_terrains.py` | `HfPerlinPotholeTerrainCfg` |
| `xterra_loco/mjlab/tasks/velocity/mdp/rewards.py` | `cylinder_pair_clearance`, `wheel_pair_clearance`, `wheel_command_excess`, `wheel_speed_excess` (unused), `wheel_torque_at_speed`, `track_lin_vel_x_overshoot/shortfall`, `touchdown_reach`, `swing_negative_work`, `wheel_calf_clearance`, `wheel_speed_band`, `wheel_idle_spin`, `stance_knee_band`, `stance_thigh_sweep`, `stance_wheel_drive`, `leg_load_balance`, `joint_past_default`, `motor_heat` |
| `.../mdp/curriculums.py` | `reward_weight_ramp`, `stack_scale`, `stack_levels` (must be the last curriculum term); `exclude_stack` in the terrain and speed-cap curricula |
| `.../mdp/domain_randomization.py` | `stack_intensity` and opt-in stack hooks for payload, push, friction and latency |
| `xterra_loco/mjlab/rl/runner.py` | `_remap_levels_by_name` (terrain rows kept by column name); `_CURRICULUM_PREFIXES` saves `_xt_speed*` and `_xt_stack*` |
| `config/dhav1w/*_env_cfg.py` | `clear_gap`, `clear_stack_wheel` (+ `_gap`, `_speed`, `_gap_speed`, `_gap_speed_robust`, `_gap_speed_drive`), `clear_wheel/stride/barrier/stack/judge_terrain/track/drive`, `clear_stack_wheel_speed_sprint`, `clear_stack_wheel_speed_sprint_six` |
| `config/dhav1w/__init__.py` | every task above registered with the Settle RL config and `Dhav1wMoeStrideRunner` |
| `scripts/mjlab/queue_stages.sh` | stage map plus the resume-source map |
| `scripts/rank_sweeps.py` | `--max-payload`, `--constrained`, `--max-knee`, measured-curve knee threshold, mixed-model warning |
| `tests/` | `test_clear_gap.py`, `test_m25_stages.py`, `test_m26_single_stages.py`, `test_m27_drive.py`, `test_m31_sprint.py`, `test_m35_sprint_six.py` (plus `test_terrain_persistence.py` and `test_report_stages.py`) |
| `MOE_IMPLEMENTATION_REPORT.md` | sections M.23–M.35 and stage index rows |
| `scripts/sim2sim_mujoco_dhav1w.py` | **uncommitted:** crash fix when `--analyze` is off, and status lines off by default (`--print-every`); see the side-session log |

**Commits (all on `origin/Arpit_MoE`):**

| Commit | What |
|---|---|
| `994638a` | M.23 results and the findings documents |
| `9786e99`, `100bb4d` | M.24 and M.25 stages |
| `5bcf095` | M.26 single-change stages |
| `29f1c69`, `302c11c` | M.27 drive stages; M.28 sweep and the selection rule |
| `f8175b6` | report index through M.28 |
| `7fbd00f` | M.29 sweep |
| `5ef03a8` | M.30 and M.31 (csw_sprint) |
| `a1c7ee4` | report M.32–M.34 |
| `4f54395` | M.35 (csw_sprint6) |

---

## 5. Lessons and decisions to keep

1. **Select checkpoints by sweep, not by the last checkpoint or training reward.** clear_cont lost 11 passes with more training.
2. **Sweep on the measured motor curve** (`--actuator-model measured`). Compare only within one motor model.
3. **The knee-overspeed count can't separate checkpoints on the measured curve.** Ignore it in ranking (`--max-knee 99`) until xTerra confirms the rule.
4. **Keep training terrain near the judge's heights**, at most +20–25%. Taller top rows make the per-column speed cap collapse once rows are kept on resume.
5. **Speed is limited by pay versus effort penalties, not by the motors** (thighs at 40% of 24.3 rad/s). Pay speed above 5 m/s capped at the command, relax effort at sprint, and keep every guard.
6. **Don't raise the swing-braking penalty:** it shortens the stroke (split-VPIES A8b).
7. **Attitude penalties don't cost speed:** nose-up comes with pushing harder.
8. **The drive and robust stages lose speed.** Leg restrictions (knee band, load balance, knee ×3) cut the push.
9. **Wheel rules work:** time above 40 rad/s fell from 60% to 0% in every stage that carries them.
10. **Derating:** penalise *sustained* saturation (`motor_heat`) with a margin, and leave brief launch or landing saturation free.
11. **`deploy.yaml` holds the resume-time start ranges.** For sweeps make `deploy_vx6p0.yaml`. For submission, set the trained limits.
12. **MoE actors need the `_jit.pt` file** for sim2sim and eval; `model_N.pt` can't be rebuilt as an MLP.
13. **The user's working rules:**
    - commit and push only when asked;
    - research-grounded changes;
    - nohup commands for the server;
    - TensorBoard through port 3311.

---

## 6. Reusable server scripts given during the session

These scripts live on the server in `~/arpit-hsl/`, not in git.

**Measured-curve sweep** (`run_sweeps_m32.sh`). Edit the `LIST` block for new checkpoints:
```bash
cd ~/arpit-hsl && conda activate dhav
cat > run_sweeps_m32.sh <<'EOF'
#!/usr/bin/env bash
# 2-pass sweep on xTerra's MEASURED leg curve. Heading hold only on uneven ground and obstacles.
cd ~/arpit-hsl
LOG=logs/him_rsl_rl/mjlab/dhav1w/moe_speed_unlock_scratch/phase1
OUT=analysis/scenario_sweep_dhav1w/stages_measured
JOBS=${JOBS:-8}
while read -r run name its; do
  [ -z "$run" ] && continue
  [ -f $LOG/$run/params/deploy_vx6p0.yaml ] || python scripts/make_sweep_deploy.py $LOG/$run/params/deploy.yaml --out $LOG/$run/params/deploy_vx6p0.yaml
  for it in $its; do
    P=$LOG/$run/model_${it}_jit.pt; O=$OUT/${name}_${it}; D=$LOG/$run/params/deploy_vx6p0.yaml
    [ -f "$P" ] || { echo "!!! missing $P (skipped)"; continue; }
    echo "=== $(date +%H:%M) ${name}_${it}: pass 1 (hold on: uneven + obstacles)"
    HEADING_HOLD=line SWEEP_PAYLOADS=10 scripts/eval_scenario_dhav1w.sh $P --groups A,E,H --seeds 3 --jobs $JOBS --out $O -- --deploy-cfg $D --actuator-model measured
    rm -rf $O/A/dash_flat_* $O/H/stack_flat_*
    echo "=== $(date +%H:%M) ${name}_${it}: pass 2 (hold off: flat dashes + groups B C D F G)"
    HEADING_HOLD=off SWEEP_PAYLOADS=10 scripts/eval_scenario_dhav1w.sh $P --seeds 3 --jobs $JOBS --out $O -- --deploy-cfg $D --actuator-model measured \
      || echo "!!! sweep ${name}_${it} finished with failed cases"
  done
done <<'LIST'
2026-11-27_23-32-51_csw_sprint6 csw_sprint6 <iterations to sweep>
LIST
python scripts/rank_sweeps.py --max-payload 10 $OUT/* > $OUT/ranking.txt
python scripts/rank_sweeps.py --max-payload 10 --constrained --max-knee 99 $OUT/* > $OUT/ranking_constrained.txt
echo "=== done"
EOF
chmod +x run_sweeps_m32.sh && JOBS=16 nohup ./run_sweeps_m32.sh > sweeps_m32.log 2>&1 &
```

**Status:**
```bash
cd ~/arpit-hsl && pgrep -af run_sweeps_m32 || echo "sweep not running"; grep -E "^===|^!!!" sweeps_m32.log | tail -5
```
