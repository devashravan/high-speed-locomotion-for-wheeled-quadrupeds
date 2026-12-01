# DHAV-Hy high-speed locomotion: final submission

A blind (proprioception-only) velocity-tracking policy for xTerra's DHAV-Hy wheeled quadruped.
**`final.pt`** (repository root, identical to `submission/final.pt`) is checkpoint 3289 of run `m14`: one TorchScript
network, 360 inputs (6-frame history of command, IMU and joint states) → 16 joint targets at 50 Hz.

| | |
|---|---|
| 100 m from standing, command 7 m/s (36 seeds) | 17.3 s, peak 6.48 m/s, held 6.36 m/s; 17.0 s / 6.53 m/s with 10 ms action delay |
| Tracking (8 s runs, flat) | forward within 0.1 m/s up to 5 m/s, reverse −1 m/s, sideways ±1 m/s (0.94), yaw ±1 rad/s (0.89) |
| Pushes 250 N / 0.1 s and sim-to-real cases | 96 of 102 pass, no fall |
| 10 kg payload, COM shifted ±7 cm x/y, +14 cm z | 7 of 7 pass |
| Wheel friction 0.2–1.0 | no fall, no leg spread |

Details and limitations: `submission/MODEL_CARD.md`. All numbers come from `logs/eval/`.

## 1. Setup

```bash
conda create -n dhav -c conda-forge python=3.12 && conda activate dhav
pip install -e .
pip install -r requirements.txt     # install torch from the PyTorch index for your CUDA version
python -c "import mjlab, torch, mujoco, xterra_loco; print('ok')"
```

Versions used for training: mjlab 1.5.3, MuJoCo 3.10.0, MuJoCo-Warp 3.10.0.3, Warp 1.15.0, rsl-rl-lib 5.4.0,
PyTorch 2.13.0, Python 3.12 (`requirements.txt`).

## 2. Load and check the policy

```bash
python scripts/export_final.py --check final.pt          # TorchScript loads. obs 360 -> action (1, 16)
```

How it loads and runs: `runners/README.md`.

## 3. Reproduce final.pt

Step-by-step guide with the expected output of every step: **`REPRODUCE.md`**.

`final.pt` is the end of a 53-stage training chain that starts from random weights (`train/LINEAGE.md`, `CHANGES.md`).
Every stage's end checkpoint is shipped, so each link can be re-trained from its shipped parent and compared with the
shipped result (stages 36-53: one command each). The last link:

```bash
bash train/teachers/build_m14_teacher.sh      # rebuilds the stage's teacher from m13 + the Phase4 tracker, compares with the file used: PASS
bash train/run_stage.sh 53_m14 smoke          # 13 updates on 256 envs (2-3 min): checks the setup
bash train/run_stage.sh 53_m14                # the stage: 310 PPO updates on 4096 envs from m13 @2980 (about 35 min on one RTX 4070 SUPER)
```

- **Start:** `checkpoints/52_m13/model_2980.pt`.
- **Environment:** `train/stages/53_m14.env` holds every variable of the original training process.
  It was captured by running the original launch scripts with the final call recorded instead of executed. The
  settings line it produces is identical to the original run's.
- **Output:** `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m14/`. The checkpoint `model_3289.pt` and its
  TorchScript export `model_3289_jit.pt` are the `final.pt` candidates. The original export is byte-identical to `final.pt`.
- **Checked:** re-runs of the last two links (m13 → m14 and m12 → m13) from a fresh clone matched the shipped checkpoints
  within run-to-run noise (`logs/eval/reproduction/`).
- **Determinism:** GPU training is not bit-exact. A re-run gives a policy within run-to-run noise of the shipped one,
  not the same bytes.

**Earlier stages.** Every stage's end checkpoint, written configs, settings, run log and TensorBoard curves are in
`checkpoints/`, `configs/` and `logs/training/`. `train/LINEAGE.md` gives the command of every stage; its last section
lists the known gaps.

**Training curves:** `tensorboard --logdir logs/training`.

## 4. Evaluate

```bash
python scripts/eval_policy_dhav1w.py --policy final.pt --terrain flat \
  --axes forward lateral yaw --vx -1 -0.5 0 0.5 1 2 3 4 5 6 7 --vy -1 -0.5 0.5 1 --wz -1 -0.5 0.5 1 \
  --duration 8 --transient 2.5                       # the tracking table of the model card
scripts/eval_hs_dhav1w.sh final.pt                   # xTerra's command sweep
python scripts/sim2sim_mujoco_dhav1w.py --help       # xTerra's MuJoCo driver
```

Evaluation results (speed, CoT, push recovery, payload, obstacles, friction, slopes, torque use, football-pitch
model) are in `logs/eval/` (`logs/eval/README.md`). They were produced with the scenario evaluator in `eval/scenario/`; `eval/README.md` lists
its cases (100 m dash, control, payload, pushes, terrain, friction, sim-to-real, stacked) and how to run them. The motor law in every evaluation is the measured leg
torque-speed curve with braking limited by the same curve (`scripts/_actuator.py`, default).

## 5. Layout

```
final.pt, deploy.yaml    the submitted policy (TorchScript) and its contract (gains, scales, joint order, command range);
agent.yaml               xTerra's tools read deploy.yaml from the policy's folder. Same files as submission/
submission/              final.pt, final_weights.pt (training state), deploy.yaml, agent.yaml, MODEL_CARD.md
runners/                 how the policy is defined, loaded and run
xterra_loco/             environment, rewards, curricula, domain randomisation, PPO + copy term (training code)
scripts/                 training entry point (scripts/mjlab/train.py), xTerra's evaluation scripts, export / soup tools
train/                   run_stage.sh + stages/<stage>.env (stages 36-53, one command each), teachers/ (rule-teacher
                         tools, m14 and p2 teacher builds), LINEAGE.md (all 53 stages and their commands)
configs/<stage>/         configs written by each run (env.yaml, agent.yaml, deploy.yaml), settings, launch records
checkpoints/<stage>/     end checkpoint of every stage; teachers/ = the teacher files the copy stages trained with
logs/training/<stage>/   TensorBoard curves and run logs of every stage
logs/eval/               evaluation results behind the model card
eval/                    the scenario evaluator behind those results and its case list (eval/README.md)
docs/METHOD.md           rule teachers and copy training (the method of the last stages)
tests/                   unit and runtime tests (pytest)
CHANGES.md               every change from xTerra's baseline to m14, stage by stage
report/, presentation/   technical report and novelty slides
```

## 6. Sources and licences

- **Codebases:** this repository is xTerra's starter code (built on mjlab, Apache-2.0; rsl_rl, BSD-3-Clause; MuJoCo
  and Warp, Apache-2.0; see `licenses/`).
- **Pretrained models:** none from outside. Every checkpoint in the lineage was trained here from scratch.
- **Papers whose ideas are used:** listed in `docs/METHOD.md` and in the technical report.
