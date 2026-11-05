# Six single-change ablations vs the baseline

**Baseline** = `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase1`, xTerra's starter
task, trained from scratch, unchanged. Each ablation builds the exact baseline
config and changes **one** recipe item (`xterra_loco/mjlab/tasks/velocity/config/dhav1w/ablations_env_cfg.py`).
`tests/ablations/test_ablation_configs.py` checks that every ablation differs
from the baseline only in the listed entries.

| id | task | recipe item | what changes (vs baseline) |
|---|---|---|---|
| A1 | `...-AblNoMotorCurve-Phase1` | 1 actuator model (**reversed**) | DC-motor torque-speed droop removed (no-load speed 1e4 rad/s): flat torque cap only. Gains, stall torque, cap, armature, delays unchanged. |
| A2 | `...-AblEstimator-Phase1` | 2 asymmetric AC + estimator | Actor gets a velocity-estimation head (soumil's `EstimatorMLPModel`: MLP 324→256→128→3 on the actor's own history minus commands, MSE to true body velocity, detached into the actor). Critic += payload/system descriptor (8) + wheel friction (1). PPO constants identical. |
| A3 | `...-AblRolling-Phase1` | 3 let the wheels roll | `wheel_contact_cycles` −0.005→−0.05, `wheel_air_dwell` −1→−2, new leg joint-velocity L2 −2e-3. No gait imposed; lateral/yaw relaxation kept. |
| A4 | `...-AblBriefDR-Phase1` | 4 DR to the brief | payload up to +12 kg on the 8.08 kg trunk (was +11.0), COM ±7 cm x/y (was ±2.5), z −3/+14 cm (was −3/+10), push ±1.1 m/s x/y (= 250 N·0.1 s on 22.9 kg; was ±0.6), motor strength ±10% per joint at reset (new), wheel actuation delay 1–4 steps like the legs (new). |
| A5 | `...-AblSpeedCurriculum-Phase1` | 5 speed curriculum | terrain-keyed cap 0.5→1.0 m/s replaced by soumil's tracking-gated cap 0.5→4.0 m/s (+0.1 when rel. err <0.20 or abs. err <0.15 m/s and falls <8% on the flat column; −0.1 on bad tracking or >20% falls). Tracking kernels / progress cap resized to 4.0. Lateral and yaw ranges unchanged. |
| A6 | `...-AblCaT-Phase1` | 6 constraints as terminations | hard termination at 50° pitch/roll (baseline: none, only trunk contact); CaT probabilistic termination, p = 0.25·max_i clip(c_i/c_max): leg joint beyond soft limit (c_max 0.05 rad), leg torque above 90% of cap (c_max 10%), wheels of different legs closer than 2R+2 cm. |

## Why each is set up this way

* **A1 is reversed.** The baseline already trains against the BLDC torque-speed
  curve (README §5 "Actuator torque falls with speed"; `DcMotorActuatorCfg`),
  and the README forbids tuning the characterised limits. The only way to
  measure this lever is to remove the curve and evaluate both policies under
  the real curve. **Never submit an A1 policy.** Expect little effect while the
  forward cap stays ≤1 m/s (baseline speed curriculum); the curve binds near
  the wheels' 40 rad/s.
* **A2** ports soumil's estimator (`rl/estimator.py`, runner slice injection).
  `deploy.yaml` and `mjlab_writer.py` / `sim2sim_mujoco_dhav1w.py` stay
  exactly xTerra's: the estimator spec is written to its own
  `params/estimator.yaml`. Consequence: xTerra's sim2sim/eval cannot rebuild
  an A2 policy, so A2 is a training-curve comparison only and is **not a
  submission candidate**.
* **A3** values are our choices; the papers give the principle, not weights.
* **A4**: friction (0.04–1.5), observation noise, leg latency and bumps up to
  10 cm are already in the baseline, so they are not changed.
* **A5** is the only ablation that trains above 1 m/s; the others are judged at
  the baseline's low speeds.
* **A6**: robot-robot contacts are disabled in training (robot geoms have
  conaffinity 0) but enabled in sim2sim, so self-collision is checked with a
  wheel-distance proxy. Risk: if per-step reward is negative early in training,
  termination can look attractive to the policy; watch `Episode_Termination/cat`.

## Training (WSL, repo root) — all from scratch, same seed and budget

```bash
for T in Phase1 AblNoMotorCurve-Phase1 AblEstimator-Phase1 AblRolling-Phase1 \
         AblBriefDR-Phase1 AblSpeedCurriculum-Phase1 AblCaT-Phase1; do
  FOREGROUND=1 TASK=xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-$T \
    NUM_ENVS=1536 MAX_ITER=2000 RUN_NAME=abl_${T%-Phase1} \
    bash scripts/train_hs_dhav1w.sh --seed 42
done
```

Runs log to `logs/him_rsl_rl/mjlab/highspeed/phase1/<time>_abl_<name>/`.

## Evaluation (same for every run)

```bash
R=logs/him_rsl_rl/mjlab/highspeed/phase1
bash scripts/eval_hs_dhav1w.sh $R/*_abl_Phase1/model_1999.pt              # baseline
bash scripts/eval_hs_dhav1w.sh $R/*_abl_AblRolling/model_1999.pt          # ...each ablation
# A1 must be replayed under the REAL motor curve: use the baseline's deploy.yaml
bash scripts/eval_hs_dhav1w.sh $R/*_abl_AblNoMotorCurve/model_1999.pt \
  --deploy-cfg $R/*_abl_Phase1/params/deploy.yaml
python -m tensorboard.main --logdir $R --port 6006 --load_fast=false
```

Compare: `Train/mean_reward`, `Episode_Reward/track_lin_vel_x`, `Metrics/twist/error_vel_xy`,
`Metrics/twist/error_vel_yaw`, `Episode_Termination/*`, `Curriculum/terrain_levels/mean`,
`Curriculum/speed_levels/*`, `Episode_Metrics/mean_action_acc` (jitter), and the
eval sweep's tracking error / max speed / falls / CoT.

## Verification of this implementation

* `pytest tests/ablations`: each ablation differs from the baseline only in its
  listed entries; PPO identical except A2's class swap; A4/A5/A6 values.
* `python tests/ablations/integration_smoke.py`: all 7 tasks build in the real
  mjlab env, the change is live in the simulator (A1 no-load speeds, A2 obs
  groups + estimator slices, A4 per-joint strength ratios and wheel delay, A6
  wheel pairs), PPO `learn()` runs and saves; A2 writes its estimator spec to
  `params/estimator.yaml` and deploy.yaml has no estimator block.

## Results

_Fill in after the runs._
