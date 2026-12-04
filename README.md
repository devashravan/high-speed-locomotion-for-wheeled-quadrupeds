# DHAV-Hy high-speed locomotion: final submission

A blind (proprioception-only) velocity-tracking policy for xTerra's DHAV-Hy wheeled quadruped.
**`final.pt`** (repository root, identical to `submission/final.pt`) is checkpoint 6997 of run `m36b`: one TorchScript
network, 360 inputs (6-frame history of command, IMU and joint states) → 16 joint targets at 50 Hz. It is trained
and tested under the organiser's actual wheel speed limit W (33-35 rad/s), the measured leg torque-speed curve and
braking limited by the same curve.

| | W 35 | W 34 | W 33 |
|---|---|---|---|
| 100 m from standing, command 7 m/s | 17.53 s | 17.72 s | 17.92 s |
| peak forward speed | 6.41-6.49 m/s | 6.37-6.41 m/s | 6.28-6.32 m/s |
| the same with 20 ms action delay | 18.9 s, peak 5.78 | 19.1 s, 5.73 | 19.2 s, 5.68 |

- Uneven ground at command 7 (2 / 4 / 6 / 8 cm): 4.98 / 4.03 / 3.05 / 2.50 m/s, no fall. 5 cm blocks: 3.32 m/s.
  10 cm blocks: 14 failures in 108 runs.
- 15 / 25 degree slopes uphill: 3.48 / 2.17 m/s. 10 kg payload: 4.84 m/s. 250 N push at top speed: 0 failures in 36
  runs per W.
- Motor rule (share of the dash at >= 95 % of a joint's torque limit, target < 35 %): knee 34.9 % at W 33 / 34,
  35.1-35.3 % at W 35; every other joint lower.

Details and limitations: `submission/MODEL_CARD.md`. All numbers come from `logs/eval/m36b/` (12-36 seeds per cell).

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

`final.pt` is the end of a 66-stage training chain that starts from random weights (`train/LINEAGE.md`, `CHANGES.md`).
Every stage's end checkpoint is shipped, so each link can be re-trained from its shipped parent and compared with the
shipped result (stages 36-66: one command each). The last link:

```bash
bash train/run_stage.sh 66_m36b smoke         # 13 updates on 256 envs (2-3 min): checks the setup
bash train/run_stage.sh 66_m36b               # the stage: 300 PPO updates on 4096 envs from m35 @6698
```

- **Start:** `checkpoints/65_m35/model_6698.pt`. Teacher: `checkpoints/teachers/m36b_teacher.pt` (rebuilt and checked by
  `bash train/teachers/build_teachers_58_66.sh`). Hold and anchor policy: `checkpoints/62_m26/model_6000.pt`.
- **Environment:** `train/stages/66_m36b.env` holds every variable of the original training process (the stage file
  the run was launched with).
- **Output:** `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m36b/`. The checkpoint `model_6997.pt` and its
  TorchScript export `model_6997_jit.pt` are the `final.pt` candidates. The original export is byte-identical to `final.pt`.
- **Checked:** re-runs of the links m13 → m14 and m12 → m13 from a fresh clone matched the shipped checkpoints
  within run-to-run noise (`logs/eval/reproduction/`). The links of stages 58-66 have not yet been re-run from a fresh
  clone.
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
mkdir -p /tmp/pkg && cp final.pt deploy.yaml /tmp/pkg/ &&   python eval/scenario/zero5.py run m36b=/tmp/pkg 0-11 35,34,33   # the m36b battery under the wheel limit (logs/eval/m36b/)
```

Evaluation results of m36b (100 m dash at 0 / 20 ms delay, braking, pushes, turning, uneven ground, blocks, slopes,
payload, steady commands, motor-rule shares, each at W 35 / 34 / 33) are in `logs/eval/m36b/` (`logs/eval/m36b/README.md`).
They were produced with `eval/scenario/eval_obj4.py` (the scenario evaluator with the wheel limit `XT_WHEEL_W` and the
delay options) driven by `eval/scenario/zero5.py`, with braking limited by the motoring curve (`XT_LEG_BRAKE=mirror`).
The results of the earlier submissions m17a and m14 are in `logs/eval/m17a/` and `logs/eval/m14/`; `eval/README.md`
lists the scenario cases and how to run them.

## 5. Layout

```
final.pt, deploy.yaml    the submitted policy (TorchScript) and its contract (gains, scales, joint order, command range);
agent.yaml               xTerra's tools read deploy.yaml from the policy's folder. Same files as submission/
submission/              final.pt, final_weights.pt (training state), deploy.yaml, agent.yaml, MODEL_CARD.md
runners/                 how the policy is defined, loaded and run
xterra_loco/             environment, rewards, curricula, domain randomisation, PPO + copy term (training code)
scripts/                 training entry point (scripts/mjlab/train.py), xTerra's evaluation scripts, export / soup tools
train/                   run_stage.sh + stages/<stage>.env (stages 36-66, one command each), teachers/ (rule-teacher
                         tools, m14, p2 and stage 58-66 teacher builds), LINEAGE.md (all 66 stages and their commands)
configs/<stage>/         configs written by each run (env.yaml, agent.yaml, deploy.yaml), settings, launch records
checkpoints/<stage>/     end checkpoint of every stage; teachers/ = the teacher files the copy stages trained with
logs/training/<stage>/   TensorBoard curves and run logs of every stage
logs/eval/               evaluation results behind the model card (m36b/; m17a/, m14/ = earlier submissions)
eval/                    the scenario evaluator behind those results (eval/scenario/, zero5.py battery) and its case list
docs/METHOD.md           rule teachers and copy training (the method of the last stages)
tests/                   unit and runtime tests (pytest)
CHANGES.md               every change from xTerra's baseline to m36b, stage by stage
report/, presentation/   technical report and novelty slides
```

## 6. Sources and licences

- **Codebases:** this repository is xTerra's starter code (built on mjlab, Apache-2.0; rsl_rl, BSD-3-Clause; MuJoCo
  and Warp, Apache-2.0; see `licenses/`).
- **Pretrained models:** none from outside. Every checkpoint in the lineage was trained here from scratch.
- **Papers whose ideas are used:** listed in `docs/METHOD.md` and in the technical report.
