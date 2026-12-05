# DHAV-Hy high-speed locomotion: final submission

A blind (proprioception-only) velocity-tracking policy for xTerra's DHAV-Hy wheeled quadruped.
**`final.pt`** (repository root, identical to `submission/final.pt`) is checkpoint 7595 of run `m38a`: one TorchScript
network, 360 inputs (6-frame history of command, IMU and joint states) → 16 joint targets at 50 Hz. It is trained
and tested under the organiser's actual wheel speed limit W (33-35 rad/s), the measured leg torque-speed curve and
braking limited by the same curve. m38a is the previous submission m38 with a knee-fold floor copied into the network
(stage 68): it no longer folds the knee into the hip, the largest failure class of m38 on the team's 1348-case
hard-constraint suite. It trades about 0.5 s over 100 m for that.

| | W 35 | W 34 | W 33 |
|---|---|---|---|
| 100 m from standing, command 7 m/s | 18.37 s | 18.64 s | 18.95 s |
| peak forward speed | 6.07 m/s | 5.98 m/s | 5.89 m/s |
| the same with 20 ms action delay | 19.13 s, peak 5.71 | 19.36 s, 5.64 | 19.58 s, 5.58 |

- Hard-constraint suite (1348 cases, 10 seeds): 1287.9 passed per seed (m38 1252.4, m36b 1245.3); on the 9 seeds the
  knee floor was not chosen on, 1287.6, better than m38 on every seed. Self-contact on seed 0: 52 → 25.
- Sim-to-real (fresh seeds 10000-10059, command 7, 240 runs per condition; m38 → m38a failures): motors 20 % stiffer
  30 → 1, stiffer gains kp and kd x1.2 13 → 4, drifting delay 0-20 ms 6 → 5, 2 % missed commands 9 → 6, delay jump
  0 → 0, two missed commands in a row 9 → 15; nominal 0.
- 0 failures in 12 per W on braking, 250 N push at top speed (0 of 108), turning, uneven ground, 15 / 25 degree slopes
  (3.06 / 2.12 m/s at W 34), steady commands 2-6, 10 kg payload (4.72 m/s mean over the dash); 10 cm blocks 18 of 108 (m38 23).
- Motor rule (share of the dash at >= 95 % of a joint's torque limit, target < 35 %): worst knee 28.9-30.4 % at
  W 33 / 34 / 35 (m38 33.7-34.8 %); every other joint lower.

Details and limitations: `submission/MODEL_CARD.md`. All numbers come from `logs/eval/m38a/` (12-60 seeds per cell).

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

`final.pt` is the end of a 68-stage training chain that starts from random weights (`train/LINEAGE.md`, `CHANGES.md`).
Every stage's end checkpoint is shipped, so each link can be re-trained from its shipped parent and compared with the
shipped result (stages 36-68: one command each). The last link:

```bash
bash train/run_stage.sh 68_m38a smoke         # 13 updates on 256 envs (2-3 min): checks the setup
bash train/run_stage.sh 68_m38a               # the stage: 300 PPO updates on 4096 envs from m38 @7296
```

- **Start:** `checkpoints/67_m38/model_7296.pt`. Teacher: `checkpoints/teachers/f220_for_m38a.pt` (rebuilt and checked by
  `bash train/teachers/build_teacher_68.sh`). Hold and anchor policy: `checkpoints/62_m26/model_6000.pt`.
- **Environment:** `train/stages/68_m38a.env` holds every variable of the original training process (the stage file
  the run was launched with).
- **Output:** `logs/him_rsl_rl/mjlab/dhav1w/highspeed/<date>_m38a/`. The checkpoint `model_7595.pt` and its
  TorchScript export `model_7595_jit.pt` are the `final.pt` candidates. The original export is byte-identical to `final.pt`.
- **Checked:** re-runs of the links m13 → m14 and m12 → m13 from a fresh clone matched the shipped checkpoints
  within run-to-run noise (`logs/eval/reproduction/`). The links of stages 58-68 have not yet been re-run from a fresh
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
mkdir -p /tmp/pkg && cp final.pt deploy.yaml /tmp/pkg/ &&   python eval/scenario/zero5.py run m38a=/tmp/pkg 0-11 35,34,33   # the battery under the wheel limit (logs/eval/m38a/)
python eval/scenario/motor_rules.py run m38a=/tmp/pkg                 # the motor rule at the physics rate (logs/eval/m38a/motor_rules_7595.txt)
HW_PKG=/tmp/pkg HW_SEED0=10000 python eval/scenario/hw2_sweep.py qA 7.0 60 8 nominal,drift100,jump,miss2,kp1.2,tick2,kp1.2kd1.2,realsag dash,push,brake,un4 34   # sim-to-real qualification (logs/eval/m38a/hw2/)
```

Evaluation results of m38a (100 m dash at 0 / 20 ms delay, braking, pushes, turning, uneven ground, blocks, slopes,
payload, steady commands, motor-rule shares, each at W 35 / 34 / 33; command tracking; the sim-to-real sweeps; the
1348-case hard-constraint suite over 10 seeds; another team branch's 76-case sweep over 30 seeds; extra checks) are in
`logs/eval/m38a/` (`logs/eval/m38a/README.md`). They were produced with `eval/scenario/eval_obj4.py` (the scenario
evaluator with the wheel limit `XT_WHEEL_W`, the delay options and the sim-to-real switches) driven by
`eval/scenario/zero5.py`, `eval/scenario/motor_rules.py` and `eval/scenario/hw2_sweep.py`, with braking limited by the
motoring curve (`XT_LEG_BRAKE=mirror`). The results of the earlier submissions m38, m36b, m17a and m14 are in
`logs/eval/m38/`, `logs/eval/m36b/`, `logs/eval/m17a/` and `logs/eval/m14/`; `eval/README.md` lists the scenario cases
and how to run them.

## 5. Layout

```
final.pt, deploy.yaml    the submitted policy (TorchScript) and its contract (gains, scales, joint order, command range);
agent.yaml               xTerra's tools read deploy.yaml from the policy's folder. Same files as submission/
submission/              final.pt, final_weights.pt (training state), deploy.yaml, agent.yaml, MODEL_CARD.md
runners/                 how the policy is defined, loaded and run
xterra_loco/             environment, rewards, curricula, domain randomisation, PPO + copy term (training code)
scripts/                 training entry point (scripts/mjlab/train.py), xTerra's evaluation scripts, export / soup tools
train/                   run_stage.sh + stages/<stage>.env (stages 36-68, one command each), teachers/ (rule-teacher
                         tools, m14, p2 and stage 58-68 teacher builds), LINEAGE.md (all 68 stages and their commands)
configs/<stage>/         configs written by each run (env.yaml, agent.yaml, deploy.yaml), settings, launch records
checkpoints/<stage>/     end checkpoint of every stage; teachers/ = the teacher files the copy stages trained with
logs/training/<stage>/   TensorBoard curves and run logs of every stage
logs/eval/               evaluation results behind the model card (m38a/; m38/, m36b/, m17a/, m14/ = earlier submissions)
eval/                    the scenario evaluator behind those results (eval/scenario/, zero5.py battery, motor_rules.py,
                         hw2_sweep.py sim-to-real sweep) and its case list
docs/METHOD.md           rule teachers, copy training and Steer-Search-Distil (the method of the last stages)
tests/                   unit and runtime tests (pytest)
CHANGES.md               every change from xTerra's baseline to m38a, stage by stage
report/, presentation/   technical report and novelty slides
```

## 6. Sources and licences

- **Codebases:** this repository is xTerra's starter code (built on mjlab, Apache-2.0; rsl_rl, BSD-3-Clause; MuJoCo
  and Warp, Apache-2.0; see `licenses/`).
- **Pretrained models:** none from outside. Every checkpoint in the lineage was trained here from scratch.
- **Papers whose ideas are used:** listed in `docs/METHOD.md` and in the technical report.
