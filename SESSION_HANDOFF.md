# Session handoff — DHAV-Hy high-speed locomotion (Inter IIT 15.0, xTerra)

Read this first in a new session, together with `CHANGES.md` (what changed in the code)
and `README.md` (xTerra's rules). This file records what was done, why, what was measured,
what was decided, the pitfalls hit, and what to do next.

---

## 1. Goal and hard rules

Train a **blind** RL policy for the DHAV-Hy wheeled quadruped: fast, no falls,
controllable. Scored on speed first, then cost of transport, **yaw control at speed**,
push recovery, not falling; the real run is 60 %; two hardware attempts.

README rules we follow strictly:
- Architecture in committed code must match `final.pt`; ship `final.pt` + `deploy.yaml` +
  `agent.yaml` from the **same run**. `deploy.yaml` is the contract (joint order, scales,
  gains, clips, obs layout, velocity limits) — check it before every push.
- Actor sees proprioception only (encoders + IMU). Privileged info → critic only.
- History length may change, **term-major oldest-first ordering may not**.
- Don't touch gains / action scales / limits / masses / actuator curves (characterisations).
- Decimation 2 or 4. Warm-starting needs identical obs/action widths.
- Prefer papers from 2023 onward.
- Operating envelope: payload ≥ 10 kg (COM ±7 cm x/y, +14 cm z), 250 N × 0.1 s push,
  obstacles ~10 cm, 70° tilt = fall. Rolling tops out at 40 rad/s × 0.086 m = 3.44 m/s;
  beyond that only legs add speed.

User's working rules for the assistant: confirm plans before editing files; never change
existing behaviour — add new task IDs / opt-in parameters; use real sources, no guessing;
verify everything (tests + real mjlab); keep old runs reproducible.

## 2. Machines and environment

- **Laptop (Windows)**: repo `C:\Users\AdmiN\Desktop\high-speed-locomotion-for-wheeled-quadrupeds`,
  branch `umang-updated` → pushed with `git push origin umang-updated:umang`.
  `local_runs/` holds downloaded checkpoints (untracked; don't commit).
  No NVIDIA GPU. A scratch Python venv (assistant's) has torch 2.15 CPU, mujoco 3.10,
  mjlab 1.5.3, rsl-rl 5.4.0 — enough for CPU tests, config builds, a tiny CPU env and the
  MuJoCo evals.
- **GPU box "OptiPlex"**: `mars@10.61.0.192`, Ubuntu 22.04, RTX 4070 SUPER 12 GB, driver
  580 (CUDA 13). Repo `~/high-speed-locomotion-for-wheeled-quadrupeds`, branch `umang`.
  Venv `~/venvs/dhav` (Python 3.12.7 from Anaconda; torch 2.13 cu128 + requirements.txt).
  - `~/.bashrc` sources **ROS Humble** → `PYTHONPATH` full of py3.10 packages, and
    `MUJOCO_GL=osmesa`. Always `unset PYTHONPATH` and use `MUJOCO_GL=egl` (the venv
    activate script was patched to do this; new tmux windows need `source ~/venvs/dhav/bin/activate`).
  - pytest needs `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (ROS pytest plugin breaks it).
  - Scripts copied from Windows may lack +x → run with `bash script.sh`.
  - No display over SSH: viewers fail; record videos (EGL) instead.
- **TensorBoard**: on OptiPlex `tensorboard --logdir_spec V2:v2_batchA,V2Hard:v2_batchB --port 6006`
  from `logs/him_rsl_rl/mjlab/dhav1w/`; laptop `ssh -N -L 6006:localhost:6006 mars@10.61.0.192`.
  The assistant can read it from the laptop via `http://localhost:6006/data/plugin/scalars/...`
  (a pull script was used: mean of the last 10 % of points per tag).

### Training mechanics
- Log path: `logs/him_rsl_rl/mjlab/dhav1w/<XTERRA_LOG_BUCKET>/<date>_<run_name>/`.
- `--resume true --load_run <dir> --checkpoint model_N.pt` searches **inside the bucket**
  → set `XTERRA_LOG_BUCKET` to the bucket the run lives in.
- **`--max_iterations` is ADDITIONAL** on resume (rsl-rl: total = start + N).
- `--warm_start <ckpt.pt>`: actor+critic weights only; iteration, optimizer, speed cap,
  terrain levels restart. Use the plain `.pt` (not `_jit.pt`).
- VPIES runs also write `model_N_jit.pt` — use that for eval/sim2sim/deploy.
- Throughput at 1536 envs: MLP ~0.7 s/it, VPIES ~0.92 s/it (~48k steps/s). PyTorch peak
  ~2.4 GB (plenty of headroom).

## 3. Code delivered (summary; details in CHANGES.md)

1. **VPIES** actor + PPO (`xterra_loco/vpies/`), tasks `-VPIES*`. Jit export for eval.
2. **Tracking speed curriculum** (`xterra_loco/curriculum/tracking.py`): held at-cap dashes,
   version-tagged episodes, mature start-time buckets, fixed check boundaries, resume-safe.
   **Command-relative terrain promotion.** Per-command reward width.
3. **Shared reward fixes** (`4877124`): base_height above terrain, penalty caps.
4. **NaN observation guard**; **continuous course eval** (`scripts/eval_course_dhav1w.*`).
5. **Batch A** (`-V2`): progress clip 1.05×|cmd|, flat-only + abs-error speed gate,
   terrain levels kept on resume, fell_over 70°, yaw std 0.5 + ramped linear yaw term.
6. **Batch B** (`-V2-Hard`): curb-ring and separated-block terrains (2 → 12 cm), no drop
   column, stall-relaxed air dwell, face-contact lift reward, per-column stats,
   120-episode speed decisions.

Tests: `tests/test_vpies.py` (15), `tests/test_speed_curriculum.py`,
`tests/test_obs_guard.py` (4), `tests/test_obstacle_terrains.py` (mujoco/mjlab) — 54 pass.

### How things were verified (keep doing this)
- CPU unit tests + **mutation checks** (remove a safeguard, confirm a test fails).
- Real-mjlab CPU harness: build the task env (num_envs 8–12, 3–4 terrain rows), run 2 PPO
  iterations with the real runner, save/resume/warm-start checkpoints.
- Config audit: build every task's full config at the pre-change commit (git worktree) and
  now, diff field by field → old tasks identical (only inert default fields added).
- `deploy.yaml` diff with the repo's own writer for old vs new tasks → identical except
  `twist_command.lin_vel_x` (starting cap).
- Eval loaders: `submission/final.pt` and a VPIES `_jit.pt` both evaluate.

## 4. Experiments and results

### 4.1 Ablation (1536 envs, 3000 its, seed 42; bucket `ablation_20261103_014834`)
| Model | What | Outcome |
|---|---|---|
| m1 | xTerra Phase1 baseline (user's 1040-it run; checkpoint not on OptiPlex) | — |
| m2 | MLP + tracking curriculum | finished; **cap stuck at 0.5** (track 0.68, falls 8–15 %); lost ~850 its to the overspeed exploit; drives 3 m/s when asked 1.5 |
| m3 | VPIES + tracking curriculum | NaN crash at ~1727 (sensor NaN, not weights); cap **2.0**, terrain ~5.8; best of the set |
| m4 | VPIES + xTerra curriculum | NaN crash at 637, resumed to 3000; cap ≤ 1.0 by design; terrain stuck ~0 (12 m bar) |

β (S-KL) stayed at its floor 0.01 (scaffold KL ~0.015 ≪ target) → scaffold carries little
information; worth testing `-VPIES-NoScaffold`.

### 4.2 Course eval (full course, 0.5–2.0 m/s): basic (submission/final.pt), m2, m3
All stop at the **random 10–20 cm blocks** (≈12.6–13.9 m of 53.8): slow → stuck, fast →
roll 50–59° and fall. On start/uneven: m3 tracks best (1.00 at 1.0, 1.48 at 1.5), m2
overspeeds (2.44 at 1.5), basic undershoots. Nothing passes obstacles above the wheel
radius (8.6 cm) — no stepping skill.

### 4.3 Batch A: V2 vs control (both from m3 @1700, +1500 its)
| | V2 (new rules) | Control (old rules) |
|---|---|---|
| cap | **2.12 avg, 2.25 end** | 2.00 throughout |
| at-cap tracking | **0.89** | 0.77 |
| episode length | 641 | 643 |
| falls | 0.43 | 0.43 |
| terrain | 8.9 | 10.2 |
| wobble / action rate / σ | −0.036 / −0.29 / 0.63 | −0.042 / −0.30 / 0.65 |
**Verdict: Batch A wins on speed at no cost.** (Rising σ/jerkiness is from longer
training on harder terrain — the control shows it too.)

### 4.4 Batch B: V2-Hard (warm from V2 @1499, 2000 its; bucket `v2_batchB`)
End: cap **2.59** (abs err 0.33, near the 0.35 gate → near its real limit), terrain 11.7,
episode 657, fell_over 0.34, yaw lin 0.11, σ 0.69 (rising), action rate −0.35.
Per column: flat 12.1, **blocks 12.4, curb_rings 10.8**, slopes 13.0/13.3 (falls 0.23 —
now the main fall source), rough 10.3. **`lift_limb_on_face` = 0 all run.**
Obstacle height ≈ 0.02 + 0.10·level/19 → curbs ~7.7 cm, blocks ~8.5 cm: still at/below the
wheel radius, so the robot rolls over them and never stalls on a face. **Stepping was
never actually required yet** — this is not evidence that it can't learn to step.

## 5. Decisions made (and why)

- Keep VPIES (m3 ≫ m2). Build on V2 (Batch A confirmed). Build Batch B on V2.
- Speed decision on the flat column only, with an absolute-error gate.
- Yaw: std 0.5 + continuous ramped linear term (reviewer caught a discontinuity in a gated
  version). Yaw curriculum (Batch C) only after speed is stable.
- Obstacles: rings (no bypass — the course showed bypassing), separated blocks (no
  impassable clusters), clear spawn, first ring lower. Lift reward small and stall/face
  gated to avoid hopping.
- Rejected / deferred from the teammate's CHANGES file: their estimator (VPIES covers it),
  their curriculum (ours stricter), deploy.yaml estimator block, Phase3 stages 3–5,
  per-terrain friction, corridor training (blind policy can't use walls; keep as eval).
- deploy.yaml twist range: leave for test runs; must be fixed before the final run
  (retraining from scratch would still record the starting cap).

## 6. Open items / next steps (in priority order)

1. **Get stepping actually tested**: the obstacles must exceed ~9 cm. Options:
   (a) resume V2-Hard (`model_1999.pt`, +2000 its; A3 now restores terrain levels);
   (b) a focused stepping stage: mostly rings/blocks + ≥ 20–30 % flat (keeps the speed
   exam and flat skills), obstacle height range shifted up (e.g. 0.06 → 0.14 m), warm-start
   from V2-Hard, then return to the mixed task for the final.
2. Add hop-vs-step metrics (MetricsTermCfg, V2-Hard only): |base vz|, base-high fraction,
   airborne wheel count, all-four-wheels-airborne fraction, long-air fraction.
3. Action-noise / smoothness ablation: std cap ~1.0 (now 4.0) + `entropy_coef` 0.005.
4. Turning eval (D1 speed × yaw sweep both signs, slip/falls; D3 standing-still under yaw)
   → then Batch C (yaw cap after speed ≥ 1.5, feasible-yaw loose bound, turn-at-speed and
   pure-yaw lanes, 80 % rate-limited / 20 % step yaw commands, later 2-D grid).
5. Slope falls (0.23 at ~17°) — check the slope columns separately.
6. Before the final from-scratch run: fix `deploy.yaml` twist range at checkpoint time;
   decide energy/CoT reward (cost them top speed), push/payload envelope to PS values.
7. Single-variable ablations later: push interval 5–10 s, friction floor 0.25, adaptive
   +0.5 cap step, scoring the first 7 s of dashes.
8. Ask xTerra: how the hidden evaluator loads non-MLP policies (we ship TorchScript), the
   arena floor material (friction).

## 7. Pitfalls hit (don't repeat)

- Parallel course evals overwrote one shared scene file → now hash-named per course.
- Fall check by course position misread "beside the deck" as a fall → downward terrain ray.
- `--resume` with the wrong `XTERRA_LOG_BUCKET` → "No run directories found".
- `tmux attach v2a` is wrong → `tmux attach -t v2a`.
- Placeholders like `<optiplex-ip>` were typed literally; `$HOME\Downloads` in bash.
- `python` missing outside the venv; viewers need a display; video needs EGL.
- NaN in critic obs crashed runs → guard in place; if `[WARN] non-finite obs` appears,
  it names the sensor to fix.
- Comparing `mean_reward` across tasks with different reward sets is meaningless.
- V2 yaw reward value (0.74 vs 0.17) is mostly the wider kernel, not 4× better turning.

## 8. Command cheat sheet

```bash
# OptiPlex session
source ~/venvs/dhav/bin/activate && cd ~/high-speed-locomotion-for-wheeled-quadrupeds && unset PYTHONPATH DISPLAY
git pull --ff-only origin umang
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q

# train (warm start); resume: --resume true --load_run <dir> --checkpoint model_N.pt (N more its)
XTERRA_LOG_BUCKET=<bucket> env -u PYTHONPATH -u DISPLAY MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $HOME/venvs/dhav/bin/python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-VPIES-SpeedCurr-V2-Hard --num_envs 1536 --device cuda:0 \
  --seed 42 --logger tensorboard --headless --warm_start <ckpt.pt> --max_iterations 2000 --run_name <name>

# course eval (headless, with video)
VIDEO=1 OUT=analysis/course/<name> bash scripts/eval_course_dhav1w.sh <model_N_jit.pt> \
  --video-width 640 --video-height 480 [--sections start uneven stairs drop push corridor finish]

# sim2sim video (needs --analyze to avoid an xTerra bug; --model is the scene)
python scripts/sim2sim_mujoco_dhav1w.py --model xterra_loco/mjlab/assets/dhav1w/xmls/scene_flat.xml \
  --policy <ckpt> --cmd-vel 1.5 0 0 --duration 10 --video-out videos/x.mp4 --analyze
```

```powershell
# laptop: commit only code (never local_runs/), push to the branch the OptiPlex pulls
git push origin umang-updated:umang
# download a checkpoint + its params (eval needs params/deploy.yaml next to it)
scp mars@10.61.0.192:<run_dir>/model_N_jit.pt local_runs\x\ ; scp mars@10.61.0.192:<run_dir>/params/* local_runs\x\params\
```

Current checkpoints: V2 `v2_batchA/2026-11-04_01-29-15_v2A_warm_m3/model_1499*.pt`;
V2-Hard `v2_batchB/2026-11-04_02-56-26_v2B_hard_warm_v2A/model_1999*.pt`;
m3 `ablation_20261103_014834/2026-11-03_02-27-39_m3_vpies_speedcurr/model_1700*.pt`;
control `ablation_20261103_014834/2026-11-04_02-10-41_m3_control/model_3199*.pt`.

## 9. Suggestions for the next assistant session

- Start by reading README.md, CHANGES.md and this file; confirm the current branch head.
- Keep the working style: propose → get approval → implement in new task IDs/opt-in
  params → test (unit + real-mjlab CPU harness + config diff vs previous commit) → give
  exact commands.
- Pull TensorBoard numbers directly (laptop localhost:6006) rather than reading screenshots.
- Next concrete work: the stepping stage (6.1), hop metrics (6.2), std/entropy ablation
  (6.3), turning eval (6.4). Judge each batch against a control run.
