# Phase 7: single-stage adaptive PPO + CaT (stability first)

This replaces the teacher → DAgger student → fine-tune chain with **one PPO run on the deployed
(blind) policy**, trained on harder terrain and stronger disturbances, with safety rules as soft
terminations. The plan behind it is [phase7_stability_first_plan.md](phase7_stability_first_plan.md).

Task: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase7` · logs: `logs/him_rsl_rl/mjlab/dhav1w/phase7/`
· launcher: `scripts/train_phase7.sh` · checks: `scripts/test_phase7.py`

## Why PPO (not SAC/DDPG)

With 4096 parallel GPU envs, on-policy PPO is the standard and the best-tested choice for legged
locomotion. Off-policy SAC/DDPG pay a replay-buffer and critic cost per sample, are known to be
brittle with this many envs and hard terrain, and would mean rewriting the runner, the symmetry
augmentation and the export. Everything that changes the result here (the model, CaT, terrain,
commands, DR) plugs into PPO.

## What changed vs Phase 6b

| | Phase 6b | Phase 7 |
|---|---|---|
| Pipeline | privileged teacher → DAgger student → BC-guided fine-tune | **one PPO run** on the blind policy (no teacher) |
| How the blind policy learns the hidden state | imitate the teacher's latent | **RMA-style extrinsics regression**: history encoder → z → decoder predicts payload/COM/inertia, wheel friction, push wrench, wheel contact, height scan (209-d, normalised) + velocity estimator |
| Safety rules | penalties only | **CaT** soft terminations: tilt > 37°, roll/pitch rate > 3 rad/s, leg-link ground contact, torque beyond the motor envelope → future return × (1 − δ) |
| Command seen by the policy | the cell's capped command | **full-stick lane** (30 %): sees up to fleet cap + 0.5 m/s, rewarded for the cell's safe speed. This is how the evaluator drives it |
| Sweeps | none | **yaw-rate sine sweeps** (12 % of segments, 0.2–0.8 Hz) |
| Terrain | 6 columns; `random_rough` ignored difficulty (all rows 10 cm) | **9 columns**: rough 0→12 cm (now graded), blocks to 16 cm, stairs to 15 cm, **waves**, **perlin**, **steps** (wide step-up/down) |
| Disturbances / DR | payload, COM, friction, encoder bias, delay, pushes | + **leg Kp/Kd ±15–20 %, motor strength 0.85–1.1**, **velocity kicks** every 8–14 s |
| Speed exam (raise / lower / hard drop on falls) | 10 % / 20 % / 30 % | **5 % / 12 % / 25 %**; grid reseeded at 0.65 × the carried cap |
| Other rewards | | lateral load-transfer penalty at speed; CoT bonus 0.75 → 1.0 |

Deploy contract unchanged: 60 × 24 term-major actor vector in, 16 actions out; deploy.yaml's
observation terms are identical (the actor still reads `command_name: twist`).

## Files (all new except the task import in `config/dhav1w/__init__.py` and new eval scenarios)

| File | Contents |
|---|---|
| `xterra_loco/mjlab/rl/phase7_adaptive.py` | `AdaptiveModel`, `AdaptivePPO` (extrinsics pass + CaT returns) |
| `config/dhav1w/phase7_env_cfg.py` | the env (built on Phase 6b) |
| `config/dhav1w/phase7_rl_cfg.py` | runner cfg + `Phase7Runner` (wires CaT, curriculum carry-over) |
| `config/dhav1w/phase7_tasks.py` | task registration (imported from `config/dhav1w/__init__.py`) |
| `mdp/phase7_commands.py` | observed vs target command, sweep lane, `twist_target` view |
| `mdp/phase7_rewards.py` | `cat_constraints`, `lateral_load_transfer` |
| `mdp/phase7_events.py` | `leg_actuator_dr` |
| `scripts/test_phase7.py` | live-env checks (CPU or GPU) |
| `scripts/train_phase7.sh` | launcher |
| `scripts/custom_eval_dhav1w.py` | + `sweep_vx`, `sweep_wz_{0p25,0p5,1}hz`, `sweep_wz_fullstick`, `sweep_vy`, `sweep_push_turn`, `mixed_fullstick` (gate scenarios) |

Verified on the Mac (CPU, mjlab 1.5.3 / rsl_rl 5.4.0, same as mars): `test_phase7.py` PASS; 2-iteration
trainings from scratch and from the P6b checkpoint; TorchScript export equal to the model; export
passes `check_submission.py`. **Not verified: anything about learning (this needs the GPU run).**

## Run on mars

```bash
cd ~/interiit/high-speed-locomotion-for-wheeled-quadrupeds
source /home/mars/venvs/dhav/bin/activate
tmux new -s p7
bash scripts/train_phase7.sh                 # warm start from the P6b fine-tune model_3600, 10000 it
```

Options: `WARM=/abs/model_N.pt` (another donor), `WARM=none` (from scratch), `ITERS=…`,
`NUM_ENVS=…`, `RUN=…`, `XT7_FULLSTICK=0.3`, `XT7_SWEEP=0.12`, `XT7_CAT_MAX=0.5`.

The warm-start log should show:
- `AdaptiveModel: donor has no extrinsics decoder; 7 tensors start fresh`
- `terrain grid columns changed (6 -> 9); terrain levels restart at 0, speed cap kept.`
- `Phase6 speed grid seeded from base 3.11 m/s` (0.65 × 4.78)
- `Phase7: CaT soft terminations wired`

## What to watch (TensorBoard)

| Tag | Healthy |
|---|---|
| `Loss/extrinsics` | falls from ~1.0 toward 0.3–0.5 (some targets, e.g. random pushes, are not predictable) |
| `Loss/cat/delta_mean`, `Loss/cat/violation_frac` | small and falling; violation_frac well under 5 % after ~1000 it |
| `Episode_Termination/fell_over`, `/base_contact` | falling; this is the number that matters for qualifying |
| `Curriculum/terrain_levels/mean` | climbs back from 0 (new layout) |
| `Curriculum/speed_levels/cap/<terrain>/easy` | flat rises; rough columns lower; nothing collapses |
| `Curriculum/speed_levels/atcap_fall_frac/worst_cell` | under 0.10 |
| `Episode_Reward/lateral_load_transfer` | near 0 |
| `Metrics/twist/fullstick_frac` | about 0.2–0.3 |

**Go / no-go at ~3000 iterations:** falls lower than the P6b fine-tune's (per-cell 8–30 % in its saved
grid), terrain level above 8, flat cap ≥ 3.5 m/s. If the policy collapses early (falls up, entropy up),
first try `XT7_CAT_MAX=0.25`, then `XT7_FULLSTICK=0.15`.

## Evaluate and submit

```bash
python scripts/custom_eval_dhav1w.py -p <run>/model_N.pt --vmax 4.0      # full battery incl. sweeps
python scripts/make_submission.py --ckpt <run>/model_N.pt --vx-max 4.0   # then update MODEL_CARD.md
python scripts/check_submission.py submission --expect-vx 4.0
```

Pick the checkpoint with **no falls on the whole battery**, then the best speed. The run's
`params/deploy.yaml` has `lin_vel_x` = the 9 m/s ceiling; `make_submission.py` sets the real value.

## Known gaps

- Our sim2sim does **not** reproduce the leaderboard's "sweep" fall: the P6b policy that fell there
  survives every new sweep scenario at 0.5 and 4.5 m/s. The evaluator's sweep scene is probably physical
  (a moving bar, or terrain we don't model). Phase 7's velocity kicks and pushes are the closest proxy.
  A description or video of that scene would let us model it.
- No low-friction terrain patches (friction is randomized per robot, not per patch).
- No mixed-segment course tiles; `perlin` and `steps` are the closest.
