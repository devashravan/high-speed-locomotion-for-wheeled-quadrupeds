# Phase 5: speed above the rolling limit

The wheels stop driving at 40 rad/s × 0.086 m = 3.44 m/s. Above that, the legs
have to push. Phase 4 capped the forward command at 4.0 m/s and penalised the
gait features that leg pushing needs. Its fine-tuned student reaches about
3.4 m/s at a 5 m/s command.

Phase 5 keeps the Phase 4 env: the same actor, critic and privileged
observations and the same networks, so Phase 4 checkpoints load unchanged. **No
existing file changes behaviour.** Everything is in new files, plus one import
line at the end of `config/dhav1w/__init__.py`, which is needed to register the
tasks.

| File | Contents |
|---|---|
| `config/dhav1w/phase5_env_cfg.py` | `dhav1w_phase5_env_cfg()`: the Phase 4 env plus the changes below |
| `config/dhav1w/phase5_rl_cfg.py` | Phase 5 runner configs (Phase 4 networks; experiments `mjlab/dhav1w_phase5_*`) |
| `config/dhav1w/phase5_tasks.py` | Registers `...-Phase5-Teacher`, `...-Phase5-Student`, `...-Phase5-Student-Finetune` |
| `mdp/phase5_rewards.py` | `speed_gated` (fades a penalty out at high forward commands), `beyond_roll_speed` |
| `mdp/phase5_curriculums.py` | `speed_from_tracking_rel_above`: the Phase 3 speed exam, relative-error-only above a 3.4 m/s cap |

## Changes compared with Phase 4

| Change | Value |
|---|---|
| Speed curriculum ceiling | 4.0 → `XT_X_MAX` (default 6.0 m/s) |
| Speed exam above a 3.4 m/s cap | relative error (raise < 20 %, lower > 40 %) and falls (raise < 8 %, lower > 20 %) only |
| `wheel_air_dwell`, `wheel_contact_cycles`, `stance_symmetry` | unchanged for forward commands ≤ 3.0 m/s, fade out from 3.0 to 3.4, off above 3.4 |
| `beyond_roll_speed` (+1.0) | `clamp((v_x − 3.2)/(cmd_x − 3.2), 0, 1)`, faded in over 3.2–3.6 m/s of command; overshoot is not paid |
| `directional_progress` | `max_progress_rate` raised to the ceiling |

The tracking kernels keep Phase 4's std ceiling of 1.6 m/s, so tracking is as
sharp as before at every speed.

## Training (mars, inside tmux)

```bash
# 1. Teacher: continue the Phase 4 teacher. --resume_from keeps its curriculum (cap 4.0, terrain ~13).
PYTHONUTF8=1 python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Teacher \
  --num_envs 4096 --device cuda:0 --max_iterations 3000 --logger tensorboard --run_name p5_teacher \
  --resume_from <p4_teacher run>/model_2999.pt --headless

# 2. Student distillation
XTERRA_TEACHER=<p5_teacher run>/model_N.pt PYTHONUTF8=1 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student --num_envs 4096 --device cuda:0 \
  --logger tensorboard --run_name p5_student --headless

# 3. Student fine-tune
XTERRA_TEACHER=<p5_teacher run>/model_N.pt PYTHONUTF8=1 python scripts/mjlab/train.py \
  --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student-Finetune --num_envs 4096 --device cuda:0 \
  --logger tensorboard --run_name p5_student_ft --warm_start <p5_student run>/model_N.pt --headless
```

What to watch:
- `Curriculum/speed_levels/speed_cap_x` should climb past 4.0.
- `Episode_Reward/beyond_roll_speed` should rise.
- `speed_levels/atcap_fall_frac` and the per-terrain fall fractions show whether the extra speed costs stability.

## Submitting

A fresh run's `params/deploy.yaml` records the curriculum's starting box
(`lin_vel_x: [-0.5, 0.5]`). Set `lin_vel_x` to the cap the run reached before
copying it into `submission/`, and check the rest of `deploy.yaml` against the
run (CLAUDE.md, submission contract).
