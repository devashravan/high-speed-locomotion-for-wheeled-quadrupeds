# Reproducing final.pt: step by step

`final.pt` is the m14 policy, checkpoint 3289. It is the last stage (53) of the training lineage in `train/LINEAGE.md`.
These steps re-train that stage from its shipped parent with the exact original settings, then compare the result with
`final.pt`. Commands run from the repository root, in bash on Linux.

**You need:**
- an NVIDIA GPU with about 8 GB of memory (the original run used 7.1 GB on an RTX 4070 SUPER, 12 GB);
- conda;
- about 3 GB of disk;
- about 45 minutes in total.

## 1. Get the code

```bash
git clone --branch final-submission <this repository's URL> dhav-final
cd dhav-final
```

## 2. Set up the environment

```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt     # install torch from the PyTorch index for your CUDA version
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
```

**Expected:** `ok`.

## 3. Check the shipped policy

```bash
python scripts/export_final.py --check final.pt
md5sum final.pt checkpoints/53_m14/model_3289_jit.pt
```

**Expected:**
- `TorchScript loads. obs 360 -> action (1, 16)`;
- the same md5 twice, `c077f037fb99c4718dad0034c2e2b608`: `final.pt` is the m14 training run's own export.

## 4. Rebuild the teacher of the last stage

The last stage copies a *teacher*: the parent policy m13 with small observation-based rules around it (`docs/METHOD.md`).
This step rebuilds it from the shipped m13 policy and the Phase4 tracker, and compares it with the teacher file the
training used.

```bash
bash train/teachers/build_m14_teacher.sh
```

**Expected:** `largest action difference 0` and `PASS`.

## 5. Smoke test (2–3 minutes)

```bash
bash train/run_stage.sh 53_m14 smoke
```

**What it does:**
- 13 updates on 256 environments, from `checkpoints/52_m13/model_2980.pt`;
- uses the environment file `train/stages/53_m14.env`, which holds every variable of the original training process.

**Expected:** no error. A run folder `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m14_smoke/` with checkpoints and
`params/`. Its `env.yaml` equals `configs/53_m14/env.yaml` except `num_envs` and file paths. Its `agent.yaml` differs
only in `max_iterations` and `run_name`.

## 6. Re-train the last stage (about 35 minutes)

```bash
bash train/run_stage.sh 53_m14
```

**What it does:** 310 PPO updates (10 critic-only, then 300 with the copy term) on 4096 environments, seed 42, from m13
@2980.

**Expected:**
- the log reports `full resume from .../model_2980.pt`, `restored terrain curriculum: mean level 17.41` and the two
  teacher files;
- the run ends at update 3289 with `model_3289.pt` and `model_3289_jit.pt` in
  `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m14/`.

**Optional:** watch the run with `tensorboard --logdir logs/`, next to the original curves (`logs/training/53_m14/`).

## 7. Compare the reproduced policy with final.pt

Run the same tracking table on both. `--deploy-cfg deploy.yaml` gives the reproduced checkpoint the submitted contract,
including the ±1 m/s lateral range; its run folder holds the training-time file, which has ±0.5.

```bash
R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m14 | tail -1)
ARGS="--terrain flat --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -1 -0.5 0.5 1 --wz -1 -0.5 0.5 1 --duration 8 --transient 2.5"
python scripts/eval_policy_dhav1w.py --policy final.pt --deploy-cfg deploy.yaml --out analysis/final $ARGS
python scripts/eval_policy_dhav1w.py --policy $R/model_3289_jit.pt --deploy-cfg deploy.yaml --out analysis/reproduced $ARGS
python train/compare_tables.py analysis/final/runs.csv analysis/reproduced/runs.csv
```

**Expected:**
- The `final.pt` table equals the shipped one (`logs/eval/tracking_table/runs.csv`); this evaluation is deterministic.
- The reproduced policy is close to it, but not equal. GPU training is not bit-exact, so a re-run is another sample of
  the same recipe. For our re-run, the largest table difference was 0.11 m/s in vx at the 7 m/s command (an 8 s mean
  that still contains the acceleration); every other value was within 0.01.
- Our own re-run from a fresh clone, screened against `final.pt` on the same 36 seeds (`logs/eval/reproduction/`):

| | final.pt | our re-run |
|---|---|---|
| 100 m dash, peak / time (0 ms delay) | 6.475 m/s / 17.31 s | 6.487 m/s / 17.29 s |
| same at 10 / 20 ms delay | 6.527 / 6.363 m/s, 17.02 / 17.36 s | 6.525 / 6.364 m/s, 17.02 / 17.36 s |
| launch dip, sprint pitch | 3.8°, −2.0° | 3.8°, −2.0° |
| obstacle group / payload group | 96 / 108, 21 / 21 | 98 / 108, 21 / 21 |
| pushes + sim-to-real | 96 / 102, no fall | 94 / 102, one fall (front push while braking from top speed) |

## 8. Further checks (optional)

```bash
scripts/eval_hs_dhav1w.sh final.pt           # xTerra's command sweep
pytest tests                                  # 388 tests: unit, config and runtime (the runtime ones build environments; use the GPU)
```

## 9. Earlier stages

Every one of the 53 stages has its end checkpoint (`checkpoints/NN_<stage>/`), the configs its run wrote
(`configs/NN_<stage>/`) and its training curves and logs (`logs/training/NN_<stage>/`). `train/LINEAGE.md` gives each
stage's parent, task and how it re-runs; `CHANGES.md` describes every change from xTerra's baseline, stage by stage.

- **Stages 36–52:** the same task and algorithm as stage 53; their variables are in each stage's settings file and run log.
- **Teachers** of the copy stages: `checkpoints/teachers/`.
- **Exact code of the early stages (01–11):** the git commits listed in `train/LINEAGE.md`.
