# Hardware-ready gait line (hw-clean): how to train and check it

Goal: track every speed from 0 to 6.5 m/s with a calm gait, a good stance and
yaw inside the safe envelope; never raise the default standing position.
Plan: project doc `claude/safe-gait-plan-0-6p5.md`; maths: `docs/research/gait_maths_23nov.md`.

## Stages

| Stage | Task | Flat ceiling | What it should learn | Iterations |
|---|---|---|---|---|
| 1 Roll | `xTerra-Mjlab-Velocity-HwGaitRoll-Dhav1w-Phase1` | 3.2 m/s | Roll with 4 wheels down, turn up to 1.5 rad/s, stance, payload | 2000 |
| 2 Trot | `xTerra-Mjlab-Velocity-HwGaitTrot-Dhav1w-Phase2` | 4.5 m/s | Legs push the hubs back, diagonal trot, no flight | 2500 |
| 3 Skim | `xTerra-Mjlab-Velocity-HwGaitSkim-Dhav1w-Phase3` | 6.5 m/s | Short diagonal flights only (<= 0.1 s, hop <= 1.5 cm) | 3000 |

Same network in all three: each stage is a `--warm_start` of the previous one.

```bash
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HwGaitRoll-Dhav1w-Phase1 \
    --experiment_name mjlab/dhav1w_hw_gait --logger tensorboard
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HwGaitTrot-Dhav1w-Phase2 \
    --experiment_name mjlab/dhav1w_hw_gait --logger tensorboard \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/hw_gait/phase1/<run>/model_<N>.pt
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HwGaitSkim-Dhav1w-Phase3 \
    --experiment_name mjlab/dhav1w_hw_gait --logger tensorboard \
    --warm_start logs/him_rsl_rl/mjlab/dhav1w/hw_gait/phase2/<run>/model_<N>.pt
```

Pick the donor checkpoint by evaluation (below), not the last one.

## What is in the task

- **Commands:** `twist` (`HwVelocityCommand`)
  - Uniform over [-1, cap] with Manit's per-(terrain x difficulty) caps (`speed_grid_from_tracking`).
  - Lanes: 10 % standing, 30 % straight, 15 % dash from standstill, step changes at every 4-7 s resample.
  - Yaw inside |wz| <= min(1.5, 2.5 / |vx|), except 15 % over-asked samples; |vy| <= 0.5, fading to 0.2 at 5 m/s.
- **Reward reference:** `twist_ref` (`HwReferenceCommand`)
  - Rate-limited: 3 / 4 m/s^2 forward, 2 m/s^2 lateral, 4 rad/s^2 yaw.
  - Yaw clamped to the envelope, so over-asked turns pay only the safe part.
  - The policy observes the raw `twist`; the deploy contract is unchanged.
- **Flight budget** (`flight_budget_excess`, reward -5 and CaT): <= 0.02 s airborne below 4.5 m/s, up to 0.10 s from 5.0 m/s.
- **Body rise** (`body_rise_excess`, reward -2 and CaT, terrain-independent): grounded legs never longer than at the default stance (hip-to-axle 0.3545 m in the base frame), and in a flight the trunk <= 1.5 cm above its take-off height.
- **Rolling** (`low_speed_airborne_wheels`): wheels stay down up to 2.8 m/s; lateral commands are exempt.
- **Gait terms** (diagonal sync, no pair lifts, stride regularity, 3 cm swing clearance, stance stroke) ramp in from 3.2 m/s.
- **Stance:** wheels under the hips and track width (Deva); left-right and front-rear clearance (Arpit, `axis="x"` for the tyres).
- **Tracking:** percmd kernels on `twist_ref`, overspeed penalty, 1 s yaw and lateral bias (Arpit). No raw-speed reward.
- **CaT** (`hw_cat_delta`, p_max 0.05): motor region, calf speed, calf 0.06 rad inside its stop, tilt 30 deg, hip tuck, 2 cm wheel gap, flight budget, body rise.
- **Terminations:** trunk contact, 70 deg, any self or leg-leg contact (0.5 N), bad root state.
- **World:**
  - terrain: flat 0.45, rough to 8 cm 0.20, obstacles to 10 cm 0.15, curbs 4-10 cm 0.2;
  - evaluator wheel contact with self-collisions on;
  - payload 0-10 kg with the whole-robot COM shift; friction 0.3-1.2 per episode;
  - pushes 100-250 N; yaw moment +-1.5 N m; latency to 40 ms; motor torque x0.85-1.05.
  - Stage 1 is lighter: friction 0.4-1.2, pushes 50-150 N, 20 ms latency, payload ramped in.
- **Actor:** 12-frame mirror-equivariant velocity-estimator MLP; Deva's compensated wheel feed-forward from the first update.
- **PPO:** `project_std` (wheel std <= 0.4, legs <= 0.6), entropy 0.003.

## Gate for every checkpoint

1. Scenario sweep at the stage's `deploy.yaml` limits: `scripts/eval_scenario_dhav1w.sh <run>/model_N_jit.pt --seeds 3`.
2. Gait report: every `metrics.json` now carries
   - `gait_airborne_frac`, `gait_flight_max_s`, `gait_flight_mean_s`, `gait_flight_count`;
   - `gait_wheels_down_mean`, `gait_duty_{FL,FR,RL,RR}`, `gait_hop_max_m`.

   Targets:
   - Roll and Trot: `gait_flight_max_s` <= 0.02.
   - Skim at 6.5: `gait_flight_max_s` <= 0.10 and `gait_hop_max_m` <= 0.015.
   - All stages: `height_mean` never above 0.44 m.
3. Hardware-like ladder: `scripts/hw_ladder_dhav1w.sh <jit> --limits "<stage limits>"`.

For reference, Robust3 1000 (the fallback) on a 40 m flat dash at 7.5 m/s: airborne 49 %, flights 85 ms mean / 109 ms max, duty 12-13 % per wheel, hop 9 mm, `height_mean` 0.482 m (4 cm above the default stance).

## Watch in TensorBoard

- `Episode_Reward/flight_budget`, `roll_wheels_down`, `body_rise`: should go to ~0.
- `Loss/cat_delta_mean`: should fall below ~0.005.
- `Curriculum/speed_grid/cap/*`: the caps by terrain.
- `Curriculum/terrain_levels/mean`.
- Check the reward breakdown at iteration ~200: no single penalty should exceed ~30 % of the positive total. If `energy` or a contact term dominates, retune before going on.

## Not in this version (next questions)

- Training on the measured leg motor curve (evals only, `--leg-curve measured`).
- A touchdown-phased trot reference (Arpit's `sprint_joint_ref`) for stage 2.
- The payload head on the estimator (`rl/payload_estimator.py`, not wired here).
- Wilson-bounded fall gating in the grid exam; it uses point fall fractions with 5 % bars.
