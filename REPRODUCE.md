# Reproducing final.pt

## What final.pt is

`final.pt` (m38a, checkpoint 7595) is the end of a **68-stage training chain that starts from random weights**. Each
stage continues from the previous stage's checkpoint, with changed rewards, terrains, randomisation or a copy term:

| stages | what they do | method |
|---|---|---|
| 01–12 | Phase2 / Phase3 from scratch: velocity estimator, curricula, stairs, yaw, sprint by leg propulsion, obstacle courses, turning; 12 = weight average of three Phase3 checkpoints | PPO |
| 13–18 | Phase4: one velocity tracker over the full command range, speed, stability | PPO (15: PPO + imitation of recorded fast actions) |
| 19–35 | Phase4 arms and objectives: payload, launch posture, stance, stepping turns, knee limits, delay robustness | PPO with holds on the parent; 27–29 and 31–32 imitation of a teacher (behaviour cloning + DAgger), 30 PPO + imitation |
| 36–57 | copy stages: PPO + a copy term toward a teacher (the parent policy with small observation-based rules) for tracking, motor limits, posture, sprint, calm start, sideways and vector tracking, wheel limits, stride, obstacle entry at speed | `TrackBCPPO` |
| 58–66 | copy stages after m17a: slope climbing, smoother calves, drifting action delay, the organiser's wheel limit (33-35 rad/s), motor rules and knee-fold protection, the proportional shake rule, rough ground at speed | `TrackBCPPO` |
| 67 | sim-to-real: a front-thigh offset at high command (chosen by Steer-Search-Distil) that keeps the same-side wheels apart under timing faults | `TrackBCPPO` |
| 68 | knee-fold floor (calf target >= -2.2 rad front / -2.0 rad rear, chosen by a second Steer-Search-Distil round): removes most knee-into-hip self-contact | `TrackBCPPO` |

The whole chain is in this repository:
- **Every stage's end checkpoint:** `checkpoints/NN_<stage>/`.
- **The configs each run wrote:** `configs/NN_<stage>/`.
- **Training curves and run logs:** `logs/training/NN_<stage>/`.
- **The teacher files:** `checkpoints/teachers/`.
- **Every stage, its parent and what changed:** `train/LINEAGE.md` and `CHANGES.md`.

So the chain can be checked **link by link**: re-train any stage from its shipped parent and compare the result with
the shipped end checkpoint. Part B does this for the last link. Part C does it for any other link.

- **We checked:** the links m13 → m14 and m12 → m13, by re-training each from a fresh clone of this repository.
- **Replaying all 68 in a row:** possible (Part D). It is several days of GPU time, and the earliest stages ran on
  code that changed later (exact commits given).

Commands run from the repository root, in bash on Linux. **You need:**
- an NVIDIA GPU with about 8 GB (the runs used 7.1 GB of an RTX 4070 SUPER);
- conda;
- about 3 GB of disk.

## Part A. Setup (once)

**1. Get the code**

```bash
git clone --branch add-ww1 <this repository's URL> dhav-final && cd dhav-final
```

**2. Environment**

```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt     # install torch from the PyTorch index for your CUDA version
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
```

**3. The shipped policy**

```bash
python scripts/export_final.py --check final.pt         # TorchScript loads. obs 360 -> action (1, 16)
md5sum final.pt checkpoints/68_m38a/model_7595_jit.pt  # same md5 twice (9dc5d631...): final.pt is the training run's own export
```

## Part B. Re-train the last stage (m38 → m38a)

**4. Smoke test** (2–3 min, 13 updates on 256 envs):

```bash
bash train/run_stage.sh 68_m38a smoke
```

- `train/stages/68_m38a.env` is the stage file the training was launched with (paths point into `checkpoints/`). It
  differs from `67_m38.env` only in the start checkpoint (m38 @7296), the teacher, the run name and the CUDA allocator
  setting of the cluster it ran on (`expandable_segments:False`; allocator only, see the file's header).
- Its teacher is the shipped file `checkpoints/teachers/f220_for_m38a.pt`: m38 with a knee-fold floor (the calf target
  may not go below -2.2 rad on the front legs, -2.0 rad on the rear; `CHANGES.md`, stage 68; `docs/METHOD.md`,
  section 7). Rebuild it from the shipped m38 export and compare (CPU, seconds):

```bash
bash train/teachers/build_teacher_68.sh
```

- **Expected:** `real dash inputs (918): max |a - b| 0.000e+00` (the rebuilt and the shipped teacher give the same
  actions). The stage-67 teacher is rebuilt the same way by `bash train/teachers/build_teacher_67.sh`, the stage 58–66
  teachers by `bash train/teachers/build_teachers_58_66.sh /tmp/teachers_58_66`.

**5. Train** (300 iterations on 4096 envs from `checkpoints/67_m38/model_7296.pt`, learning rate 1e-5; about 40 min
on an RTX 6000 Ada):

```bash
bash train/run_stage.sh 68_m38a
```

- **The log shows** the teacher `f220_for_m38a.pt`, the turn teacher `f112_turn_for_m25.pt` and the hold policy
  `checkpoints/62_m26/model_6000.pt`; the wheel limit is drawn per robot (33-35 rad/s). The original run's log is
  `logs/training/68_m38a/m38a.log.gz`.
- **Output:** `model_7595.pt` and `model_7595_jit.pt` in `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m38a/`.

**6. Compare with final.pt** (CPU; `Z5_JOBS` / `HW_JOBS` set the number of parallel jobs). The battery under the
wheel limit, the motor rule and the sim-to-real sweep:

```bash
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m38a | tail -1)
mkdir -p /tmp/pkg_final /tmp/pkg_new
cp final.pt deploy.yaml /tmp/pkg_final/
cp $R/model_7595_jit.pt /tmp/pkg_new/final.pt && cp deploy.yaml /tmp/pkg_new/
Z5_CELLS=dash0,dash20,push,un4c7,blk5c7,blocks10,slope15 python eval/scenario/zero5.py run final=/tmp/pkg_final new=/tmp/pkg_new 0-11 35,34,33
python eval/scenario/zero5.py report final new
python eval/scenario/motor_rules.py run final=/tmp/pkg_final new=/tmp/pkg_new
for p in final new; do HW_PKG=/tmp/pkg_$p python eval/scenario/hw2_sweep.py s2r_$p 7.0 12 8 nominal,drift100,jump,miss2,kp1.2 dash,push,brake,un4 34; done
```

- **Re-trained policy:** close, not equal. GPU training is not bit-exact, so a re-run is another sample of the same
  recipe. The shipped results are in `logs/eval/m38a/` (battery `zero5_m38asub.json`, motor rule
  `motor_rules_7595.txt`, sweeps `hw2/`).
- The links of stages 58–68 have not yet been re-run from a fresh clone; the two links in Part C have.

## Part C. Check any other link of the chain

**Stages 36–68** (the copy stages) have one-command stage files like step 5. Those of stages 36–54 were rebuilt from
that run's own settings line through the original launch scripts, and the settings line they produce is identical to
the original's; stages 55–68 were launched with their stage files.

```bash
ls train/stages                                   # 36_d2a ... 68_m38a
bash train/run_stage.sh 52_m13                    # e.g. m12 @2740 -> m13 (the stage uses checkpoint 2980 of the run)
```

The teacher each copy stage used is shipped in `checkpoints/teachers/`. `train/LINEAGE.md` names the checkpoint of each
run that the next stage used. Compare the new checkpoint with the shipped `checkpoints/NN_<stage>/` as in step 6.

**We re-trained m13 → m14 this way** from a fresh clone (stage 53, with its teacher rebuilt first by
`bash train/teachers/build_m14_teacher.sh`: largest action difference 0, PASS).

- Scenario evaluator (`eval/README.md`) on the shipped m14 and the re-run: 100 m dash at 36 noise seeds and
  0–30 ms delay, obstacles, pushes, payload. Our result (`logs/eval/reproduction/`):

| | shipped m14 (final.pt until 2 Dec) | our re-run |
|---|---|---|
| 100 m dash, peak / time (0 ms) | 6.475 m/s / 17.31 s | 6.487 m/s / 17.29 s |
| the same at 10 / 20 ms | 6.527 / 6.363 m/s, 17.02 / 17.36 s | 6.525 / 6.364 m/s, 17.02 / 17.36 s |
| launch dip, sprint pitch | 3.8°, −2.0° | 3.8°, −2.0° |
| obstacles / payload | 96 / 108, 21 / 21 | 98 / 108, 21 / 21 |
| pushes + sim-to-real | 96 / 102, no fall | 94 / 102, one fall (front push while braking from top speed) |


**We re-trained m12 → m13 this way** from a fresh clone (`logs/eval/reproduction/`). Against the shipped m13, the re-run's
100 m dash was 6.420 m/s / 17.42 s (shipped 6.422 / 17.43), same posture and motor use, payload 21 / 21, pushes 96 / 102
(shipped 95), obstacle group 87 / 108 (shipped 94).

**Stages 01–35:** `train/LINEAGE.md`, section "Commands for stages 01-35", gives each stage's command:
- the task, its parent checkpoint in `checkpoints/`, the update count, its environment variables;
- for stages 01–11, the code it ran on, copied from its development commit into `train/code_states/<NN_name>/` (named after the last checkpoint it produced) (the configs were changed later);
- stage 15 ran on a separate code line, saved in `configs/15_entry59/code_state/`.

## Part D. The whole chain in one go

Run the stages in order, each from your own previous result: `PARENT=<your previous checkpoint> bash train/run_stage.sh
<stage>` for 36–68, and the `train/LINEAGE.md` commands for 01–35.

Expect a result close to `final.pt`, not equal:
- small run-to-run differences add up over 68 stages;
- the copy stages' teachers are the shipped files, built from the shipped parents (the m14 teacher can be rebuilt from
  any m13 with `train/teachers/build_m14_teacher.sh`; the stage 58–66 teachers are built from their parents by
  `train/teachers/build_teachers_58_66.sh`: point its input paths at your own re-trained parents; the stage 67 teacher
  by `train/teachers/gjoff.py` on your m36b, as in `build_teacher_67.sh`; the stage 68 teacher by
  `train/teachers/steer.py` on your m38, as in `build_teacher_68.sh`);
- stages 01–11 need their historical code.

## Further checks

```bash
scripts/eval_hs_dhav1w.sh final.pt                                        # xTerra's command sweep
XT_LEG_BRAKE=mirror bash eval/scenario/eval_scenario_dhav1w.sh final.pt   # the scenario battery (eval/README.md)
python eval/scenario/zero5.py run m38a=<folder with final.pt, deploy.yaml> 0-11 35,34,33   # battery under the wheel limit
python eval/scenario/motor_rules.py run m38a=<folder with final.pt, deploy.yaml>          # motor rule (physics rate)
HW_PKG=<folder with final.pt, deploy.yaml> python eval/scenario/hw2_sweep.py s2r 7.0 12 8   # sim-to-real sweep (factor list: eval/README.md)
pytest tests                                                              # 388 tests (the runtime ones need the GPU)
```
