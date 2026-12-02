# Reproducing final.pt

## What final.pt is

`final.pt` (m17a, checkpoint 4415) is the end of a **57-stage training chain that starts from random weights**. Each
stage continues from the previous stage's checkpoint, with changed rewards, terrains, randomisation or a copy term:

| stages | what they do | method |
|---|---|---|
| 01–12 | Phase2 / Phase3 from scratch: velocity estimator, curricula, stairs, yaw, sprint by leg propulsion, obstacle courses, turning; 12 = weight average of three Phase3 checkpoints | PPO |
| 13–18 | Phase4: one velocity tracker over the full command range, speed, stability | PPO (15: PPO + imitation of recorded fast actions) |
| 19–35 | Phase4 arms and objectives: payload, launch posture, stance, stepping turns, knee limits, delay robustness | PPO with holds on the parent; 27–29 and 31–32 imitation of a teacher (behaviour cloning + DAgger), 30 PPO + imitation |
| 36–57 | copy stages: PPO + a copy term toward a teacher (the parent policy with small observation-based rules) for tracking, motor limits, posture, sprint, calm start, sideways and vector tracking, wheel limits, stride, obstacle entry at speed | `TrackBCPPO` |

The whole chain is in this repository:
- **Every stage's end checkpoint:** `checkpoints/NN_<stage>/`.
- **The configs each run wrote:** `configs/NN_<stage>/`.
- **Training curves and run logs:** `logs/training/NN_<stage>/`.
- **The teacher files:** `checkpoints/teachers/`.
- **Every stage, its parent and what changed:** `train/LINEAGE.md` and `CHANGES.md`.

So the chain can be checked **link by link**: re-train any stage from its shipped parent and compare the result with
the shipped end checkpoint. Part B does this for the last link. Part C does it for any other link.

- **We checked:** the links m13 → m14 and m12 → m13, by re-training each from a fresh clone of this repository.
- **Replaying all 57 in a row:** possible (Part D). It is several days of GPU time, and the earliest stages ran on
  code that changed later (exact commits given).

Commands run from the repository root, in bash on Linux. **You need:**
- an NVIDIA GPU with about 8 GB (the runs used 7.1 GB of an RTX 4070 SUPER);
- conda;
- about 3 GB of disk.

## Part A. Setup (once)

**1. Get the code**

```bash
git clone --branch final-submission <this repository's URL> dhav-final && cd dhav-final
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
md5sum final.pt checkpoints/57_m17a/model_4415_jit.pt   # same md5 twice: final.pt is the training run's own export
```

## Part B. Re-train the last stage (m16g → m17a, about 40 minutes)

**4. Smoke test** (2–3 min, 13 updates on 256 envs):

```bash
bash train/run_stage.sh 57_m17a smoke
```

- `train/stages/57_m17a.env` is the stage file the training was launched with (paths point into `checkpoints/`).
- Its teacher is the shipped file `checkpoints/teachers/f2_for_m17.pt` (the rules are listed in `CHANGES.md`, stage 57).
- **Expected:** no error. The run's `params/env.yaml` equals `configs/57_m17a/env.yaml` except `num_envs` and file paths.

**5. Train** (310 iterations on 4096 envs from `checkpoints/56_m16g/model_4106.pt`, about 35 min):

```bash
bash train/run_stage.sh 57_m17a
```

- **The log shows:** `restored terrain curriculum: mean level 17.51`, then the teacher `f2_for_m17.pt` and the turn-hold
  file, and from the first update the statistics `d2_stats/obs_top_rows_frac` (about 0.08: the robots with a top
  command on obstacle and rough tiles).
- **Output:** `model_4415.pt` and `model_4415_jit.pt` in `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m17a/`.

**6. Compare with final.pt**, on the same commands. `--deploy-cfg deploy.yaml` gives the new checkpoint the submitted
contract (±1 m/s lateral); its run folder holds the training-time file (±0.5).

```bash
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m17a | tail -1)
ARGS="--terrain flat --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -1 -0.5 0.5 1 --wz -1 -0.5 0.5 1 --duration 8 --transient 2.5"
python scripts/eval_policy_dhav1w.py --policy final.pt --deploy-cfg deploy.yaml --out analysis/final $ARGS
python scripts/eval_policy_dhav1w.py --policy $R/model_4415_jit.pt --deploy-cfg deploy.yaml --out analysis/reproduced $ARGS
python train/compare_tables.py analysis/final/runs.csv analysis/reproduced/runs.csv
```

- **Re-trained policy:** close, not equal. GPU training is not bit-exact, so a re-run is another sample of the same
  recipe. The obstacle group (`eval/README.md`, group E) is the result this stage is about: final.pt passes 102 of 108
  with no fall; its parent m16g passes 88 with 3 falls.
- This link has not yet been re-run from a fresh clone; the two links below have (Part C).

## Part C. Check any other link of the chain

**Stages 36–57** (the copy stages) have one-command stage files like step 5. Those of stages 36–54 were rebuilt from
that run's own settings line through the original launch scripts, and the settings line they produce is identical to
the original's; stages 55–57 were launched with their stage files.

```bash
ls train/stages                                   # 36_d2a ... 57_m17a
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
- for stages 01–11, the git commit of the code it ran on (`git checkout <commit>`; the configs were changed later);
- stage 15 ran on a separate code line, saved in `configs/15_entry59/code_state/`.

## Part D. The whole chain in one go

Run the stages in order, each from your own previous result: `PARENT=<your previous checkpoint> bash train/run_stage.sh
<stage>` for 36–57, and the `train/LINEAGE.md` commands for 01–35.

Expect a result close to `final.pt`, not equal:
- small run-to-run differences add up over 57 stages;
- the copy stages' teachers are the shipped files, built from the shipped parents (the m14 teacher can be rebuilt from
  any m13 with `train/teachers/build_m14_teacher.sh`);
- stages 01–11 need their historical code.

## Further checks

```bash
scripts/eval_hs_dhav1w.sh final.pt                                        # xTerra's command sweep
XT_LEG_BRAKE=mirror bash eval/scenario/eval_scenario_dhav1w.sh final.pt   # the scenario battery (eval/README.md)
pytest tests                                                              # 388 tests (the runtime ones need the GPU)
```
