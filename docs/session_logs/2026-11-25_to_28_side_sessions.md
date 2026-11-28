# Side sessions log (2026-11-26 → 2026-11-28)

Side chats ("btw" sessions) forked from the main session logged in
[`2026-11-25_to_28_main_session.md`](2026-11-25_to_28_main_session.md). They answered quick questions and gave
server housekeeping commands without interrupting the stage work. This log covers only what happened after each
fork; the shared history is in the main log.

| # | Session (local id) | Started from | Topic |
|---|---|---|---|
| A | `89c9e6d7` "give commands to delete the unnecessary ckpts…" | 2026-11-26 11:38 | Server cleanup (checkpoints, TensorBoard files, time series); local viewer and scenario-eval setup; copying checkpoints; PD-gain experiments; what "sprint" means |
| B | `47e1f772` "I have to clear the space in server's PC…" | 2026-11-27 16:31 | Second cleanup: checkpoints of the 2026-11-25..27 stage runs, and the `analysis/` folder |
| C | `f8db476c` "does increasing nose up helps to increase the speed?" | 2026-11-27 16:23 | Nose-up pitch against speed; viewing csw_sprint_10000 locally; meaning of "knee max"; copying clear_6800 |

Server: `vineet51005@192.168.104.73`, repo `~/arpit-hsl`, conda env `dhav`.
Local repo: `~/high-speed-locomotion-for-wheeled-quadrupeds`, CPU venv `~/.venvs/dhav-cpu`.
Run local Python as `env -u PYTHONPATH ~/.venvs/dhav-cpu/bin/python`.

---

## A. Server cleanup, local evaluation setup (session `89c9e6d7`)

### A.1 Pruning old checkpoints (2026-11-26)
- **Goal:** free quota on the server without losing anything the stage line depends on.
- **`prune_stage_ckpts.sh`** (server, `~/arpit-hsl`). It deletes `model_*.pt` / `model_*_jit.pt` of the 2026-11-25 stage runs and keeps:

  | Run | Kept iterations | Why |
  |---|---|---|
  | `2026-11-25_04-24-57_clear` | 6000, 6800 | **6800 is the base of every M.24–M.30 stage**; 6000 is its reference |
  | `2026-11-25_08-59-13_success` | 4800, 6600 | fastest; best balanced |
  | `2026-11-25_13-43-29_robust` | 5400, 6600 | the report's picks |
  | `2026-11-25_02-54-06_wheel_mean` | 6400 | the report's pick |

  It runs dry by default (`DRY=1`); `DRY=0` deletes.
- **`prune_run.sh <run_folder> "<iterations to keep>"`:** a generic per-run pruner, also dry by default. It was used on:

  | Run | Kept iterations | Why |
  |---|---|---|
  | `moe_ref_scratch/phase1/2026-11-23_01-24-01_ref_scratch_hip_ref_row_caps_settle` | 2400 | the 16k-iteration high-noise scratch run; only 2400 was used |
  | `moe_speed_unlock_scratch/phase1/2026-11-24_03-48-05_tile40_priv_lat1_lowcaps` | 3200 | the Settle run resumed from it (M.20) |
  | `moe_speed_unlock_scratch/phase1/2026-11-24_19-11-42_tile40_lat12_abscaps_settle` | 4400, 5400 | **`model_4400` is the base of the Clear/Success/Robust stages** |

  csw_both was left alone at that point: it was still being swept.
- **Finding:** `logs/` was 8.5 GB, almost all checkpoints. Most of the ~295 GB of quota use is outside `~/arpit-hsl`, but the user can only delete inside their own directory.

### A.2 Pruning TensorBoard event files and eval time series
- **`prune_tb.sh`:** deletes `events.out.tfevents.*` under `logs/` and `runs/` for run folders dated before `CUTOFF`.
  - The default `CUTOFF` is `2026-11-24`. Never set it later than `2026-11-24_19`, which would delete the Settle base's curves.
  - Dry by default.
- **`prune_timeseries.sh`:** deletes sweep `timeseries.npz` files.
  - It keeps every `metrics.json` and summary, so rankings are unaffected.
  - It keeps the time series of clear_6800/6000, success_4800/6600, robust_5400/6600, wheel_mean_6400, anything with `4400` in its name, and all of `stages_m25_hold`.

### A.3 Local viewing of checkpoints
- **Copying a checkpoint.** Use `model_N_jit.pt`: the MoE actor can't be rebuilt from `model_N.pt` by the eval scripts. For example:
  ```bash
  cd ~/high-speed-locomotion-for-wheeled-quadrupeds && mkdir -p runs/clear_cont_9299 && \
  R=arpit-hsl/logs/him_rsl_rl/mjlab/dhav1w/moe_speed_unlock_scratch/phase1/2026-11-26_05-51-59_clear_cont && \
  rsync -avP vineet51005@192.168.104.73:"~/$R/model_9299_jit.pt" vineet51005@192.168.104.73:"~/$R/params/deploy.yaml" \
    vineet51005@192.168.104.73:"~/$R/params/agent.yaml" vineet51005@192.168.104.73:"~/$R/params/env.yaml" runs/clear_cont_9299/
  ```
- **Two fixes in `scripts/sim2sim_mujoco_dhav1w.py`. Both are UNCOMMITTED** (the 6-line diff in `git status`):
  1. It crashed unless `--analyze` was passed: two contact probes were created only in that mode. They are now set to `None` first (around line 1137).
  2. The periodic status lines are now off by default. Use `--print-every <s>` to turn them back on.
- **Ground scene:** `dhav1w.xml` holds only the robot, so it fell forever. `scene_flat.xml` (floor added) was generated in the same `xmls/` folder; other scenes come from `scripts/_scene_builder.py uneven|stairs`. First local test: clear_cont_9299 held 3.02 m/s at a 3 m/s command.
- **The user asked to use the scenario evaluator for evals.** The local branch has no `eval_scenario_dhav1w.py`, and its helpers differ from the server's. The server's whole `scripts/` folder was copied to **`server_scripts/`** at the repo root. It is **uncommitted** and must sit at the root, because it finds the assets one level up.
  ```bash
  cd ~/high-speed-locomotion-for-wheeled-quadrupeds && mkdir -p server_scripts && \
  rsync -avP --exclude '__pycache__' vineet51005@192.168.104.73:"~/arpit-hsl/scripts/" server_scripts/
  ```
- **Local scenario run** (100 m dash; for terrain add `--terrain` flags):
  ```bash
  cd ~/high-speed-locomotion-for-wheeled-quadrupeds && env -u PYTHONPATH ~/.venvs/dhav-cpu/bin/python server_scripts/eval_scenario_dhav1w.py \
    -p runs/csw_speed_8800/model_8800_jit.pt --deploy-cfg runs/csw_speed_8800/deploy.yaml \
    --cmd-vel 6.0 0.0 0.0 --distance 100 --actuator-model measured \
    --name dash_100m --out analysis/local_eval/csw_speed_8800/dash_100m --viewer
  ```
  - `--cmd-vel` is not clipped. Only the words `min`/`max` read the limits from `deploy.yaml`.
  - Other flags:
    - `--cmd-schedule 0:2,0,0 6:4,0,0`
    - `--ramp-s 2`
    - `--payload-kg 10`
    - `--heading-hold line`
    - `--push-force 250 --push-count 3`
    - `--video` instead of `--viewer`
- **Terrain options** (`--terrain <kind…>`):

  | Kind | What it builds | Options (default) |
  |---|---|---|
  | `flat` | plain ground | none |
  | `uneven` | bumps and potholes | `--terrain-height` (0.06), `--pothole-depth` |
  | `bars` | bars across the track | `--terrain-height` (0.10), `--terrain-spacing` (2.0) |
  | `blocks` | random boxes | `--terrain-height` (0.10) |
  | `step` | kerb up, then down | `--terrain-height` (0.10) |
  | `slope` | hills | `--slope-deg` (10) |

  - Several kinds alternate along the track, each `--segment-len` m long.
  - Layout: `--runup`, `--track-len`, `--distance`, `--seed`.

### A.4 PD-gain experiments in eval
- The eval reads kp/kd from the `deploy.yaml` passed with `--deploy-cfg` (`stiffness` / `damping`, 16 values in the order `[hip, thigh, calf, wheel] × FL, FR, RL, RR`).
- Current values: leg kp 40, kd 1.0; wheel kp 0, kd 0.5.
- **Edit a copy only**: the original is the training record. A small Python snippet writes, e.g., `deploy_kp30_kd1.5.yaml`.
- Wheel kp must stay 0: the wheels are velocity-controlled.
- Quick alternatives without editing: `--kp-scale`, `--kd-scale` (legs and wheels together), `--torque-scale`.
- **Caveat found later in the main session:** the "kp ×1.2 is faster" result was an artefact of the deploy-file DC motor model. It does not hold on the measured curve.

### A.5 Answers given
- **csw_gap_9000 top speed:**
  - 5.38 m/s held, 5.48 peak, 19.27 s for the flat 100 m on a 6 m/s command (deploy-file model).
  - With 10 kg: 5.08–5.17 m/s.
  - Its sweep: 102/114. It failed all blocks_10cm and mixed cases and 5/6 stack cases.
- **What "sprint" means:**
  - The **sprint lane** (`commands.py`, `rel_sprint_envs` 0.7): 70% of envs on the flat / random_rough / obstacles columns get forward commands drawn on [3.5, min(cap + 1, 7.5)] m/s. Half of them also turn.
    - Since csw_sprint6 the lower bound is 5.0.
  - The **`sprint_speed` reward** (+1): `clamp(min(v, cmd) − 3, 0, 4.5)` on commands ≥ 3.5 m/s.
- **"Sprint m/s" in the training table** is `Metrics/twist/sprint_v_sum ÷ sprint_cnt`: the mean forward speed while on a sprint command.
  - It runs ~3.8 m/s against the ~5.4 m/s dash, because it averages low targets, turns, rough columns and acceleration time.
  - Use `dash_flat` for top speed.
- **TensorBoard tunnel:** `ssh -N -L 3311:localhost:3311 vineet51005@192.168.104.73`, then open http://localhost:3311.
  - If you get `Address already in use`: `pkill -f "3311:localhost:3311"`.

---

## B. Second server cleanup (session `47e1f772`, 2026-11-27)

- **`clean_ckpts.sh`** (server, dry by default, `DELETE=1` to delete):
  - It covers the stage runs dated 2026-11-25..27 in `moe_speed_unlock_scratch/phase1`.
  - Per run it keeps:
    - the last checkpoint;
    - every checkpoint that has a sweep folder under `analysis/`;
    - this KEEP list:
    ```
    clear 6800 | success 4800 | clear_cont 7400 7600 | csw_both 8800 9200 | only_wheel 7800 8400
    only_barrier 7900 8500 | csw_gap 8400 9000 | csw_speed 8300 8500 8800 | only_drive 7800 7900 8200
    csw_sprint 9200 9500 9900 10000 10200 10800 | only_stride 8900 9100 | only_track 8800 | csw 7800
    only_stack 8300 | only_terrain 9100 | csw_drive 7800 | csw_both_robust 9100
    ```
  - Both `.pt` and `_jit.pt` are kept for each kept iteration.
  - `params/` and TensorBoard files are never touched.
- **Guard:** the first guard (`pgrep train.py`) blocked because an unrelated `split_vpies` training was running. The narrower guard is safe:
  ```bash
  pgrep -af "train.py.*moe_speed_unlock_scratch" || DELETE=1 ~/arpit-hsl/clean_ckpts.sh
  ```
- **`analysis/` folder:**
  - Most of its size is per-case `timeseries.npz` and `timeseries.png`. Rankings use only `metrics.json`.
  - Local copies were synced with `--exclude 'timeseries.npz'`, so time series deleted on the server are gone for good.
  - `find … -prune … -delete` fails (`-delete` implies `-depth`). The working command, which skips the running measured sweep:
    ```bash
    cd ~/arpit-hsl && find analysis -type f \( -name timeseries.npz -o -name timeseries.png \) -not -path 'analysis/scenario_sweep_dhav1w/stages_measured/*' -delete && du -sh analysis && df -h ~
    ```
    About 6268 files matched.
  - Keep `stages_m25_hold` and `stages_measured`: the current comparisons use them.

---

## C. Posture, local csw_sprint_10000 viewing, knee metric (session `f8db476c`, 2026-11-27)

### C.1 Does more nose-up pitch increase speed? **No evidence it does.**
- **A direct test isn't possible.** The policy's `base_pose` pitch command was trained fixed at 0, so commanding nose-up is out of distribution.
- **Across 19 checkpoints** (flat 100 m dash):
  - pitch against speed held: correlation −0.24, weak;
  - among the 11 checkpoints with wheel rules: −0.07, none;
  - pitch against time with the wheels above 40 rad/s: −0.39.
  - Robots at very different pitch hold the same speed: csw_speed_8800 at −1.3° and csw_gap_9000 at −5.6° both hold ~5.37 m/s.
- **Mechanism:**
  - The ground force on the wheels acts ~0.43 m below the centre of mass.
  - Wheel-motor reaction torque turns the calf and body backwards.
  - So pushing harder tilts the nose up: **nose-up comes after the push and saturation; it doesn't cause speed.**
- Within a run, pitch moves with each push (correlation 0.6–0.9 with forward acceleration).
- This fed M.34 in the main session: attitude penalties don't cost speed.

### C.2 Viewing csw_sprint_10000 locally
- **Copy:** brace lists in rsync paths aren't expanded by the local rsync, so name each file. Extra sources starting with `:` reuse the connection, so there is one password prompt.
  ```bash
  cd ~/high-speed-locomotion-for-wheeled-quadrupeds && R=arpit-hsl/logs/him_rsl_rl/mjlab/dhav1w/moe_speed_unlock_scratch/phase1/2026-11-27_03-21-33_csw_sprint && rsync -avz vineet51005@192.168.104.73:$R/model_10000_jit.pt :$R/params/deploy.yaml :$R/params/agent.yaml :$R/params/env.yaml runs/csw_sprint_10000/
  ```
- **Then make the 6 m/s deploy file.** Skipping this step gives `[ERROR] No deploy.yaml found`.
  ```bash
  env -u PYTHONPATH ~/.venvs/dhav-cpu/bin/python scripts/make_sweep_deploy.py runs/csw_sprint_10000/deploy.yaml --out runs/csw_sprint_10000/deploy_vx6p0.yaml
  ```
- **Flat dash as in the sweep's `A/dash_flat`:**
  ```bash
  env -u PYTHONPATH ~/.venvs/dhav-cpu/bin/python server_scripts/eval_scenario_dhav1w.py -p runs/csw_sprint_10000/model_10000_jit.pt --deploy-cfg runs/csw_sprint_10000/deploy_vx6p0.yaml --cmd-vel max 0 0 --distance 100 --heading-hold off --actuator-model measured --name dash_flat --out analysis/local_eval/csw_sprint_10000/dash_flat --viewer
  ```
  - Uneven ground: `--terrain uneven --heading-hold line`.
  - Bars: `--terrain bars --heading-hold line`. Watch the front and rear wheels on the same side.

### C.3 What "knee max" and "knee median" mean in the measured-sweep table
- **Measurement:**
  - Each run records `leg_speed_peak_frac`: the fastest leg joint divided by its own no-load speed (12.15 rad/s knee, 24.3 hip and thigh on the measured curve).
  - The table multiplies it by 12.15.
  - The knee is effectively always the joint at its limit: the thighs peak at ~9.8 rad/s, 40% of 24.3.
- **"Knee max"** is the single fastest peak over all 93 runs. For csw_sprint_10000 it is 19.3 rad/s in `H/stack_uneven_s0`.
- **"Knee median"** is the median **among the runs over 12.15 rad/s**. Over all runs the median is ~11.6–11.8 for every checkpoint.
- **Every checkpoint breaks 12.15 rad/s in 33–35 of 93 runs on the measured curve:** all 18 of E, all 9 of H, 3 of 4 dashes.
  - Cause: the old model stopped giving drive torque at 9.5 rad/s, and the measured curve keeps it to 12.15, so the knees overshoot on landings.
  - The column doesn't separate checkpoints, and the old constrained limit (16 knee runs) now excludes all of them.
  - This led to the `rank_sweeps.py` knee-threshold change in the main session.

### C.4 Copying clear_6800 locally
```bash
cd ~/high-speed-locomotion-for-wheeled-quadrupeds && mkdir -p runs/clear_6800 && R=arpit-hsl/logs/him_rsl_rl/mjlab/dhav1w/moe_speed_unlock_scratch/phase1/2026-11-25_04-24-57_clear && rsync -avz vineet51005@192.168.104.73:$R/model_6800_jit.pt :$R/params/deploy.yaml :$R/params/agent.yaml :$R/params/env.yaml runs/clear_6800/
```
Then make its deploy file with `make_sweep_deploy.py runs/clear_6800/deploy.yaml --out runs/clear_6800/deploy_vx6p0.yaml`, the same form as C.2.

---

## Local state left by the side sessions

| Path | State |
|---|---|
| `runs/clear_cont_9299/`, `runs/csw_speed_8800/`, `runs/csw_sprint_10000/`, `runs/clear_6800/` | local checkpoint copies (JIT plus yamls); untracked, not for git (~57 MB) |
| `server_scripts/` | copy of the server's `scripts/`, used for local scenario evals; untracked |
| `scripts/sim2sim_mujoco_dhav1w.py` | crash fix and quiet default; **uncommitted** |
| `xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml` (and other `scene_*.xml`) | generated viewer scenes |
| `analysis/local_eval/…` | local eval outputs |
| Server: `~/arpit-hsl/prune_stage_ckpts.sh`, `prune_run.sh`, `prune_tb.sh`, `prune_timeseries.sh`, `clean_ckpts.sh` | cleanup scripts; all dry by default |
