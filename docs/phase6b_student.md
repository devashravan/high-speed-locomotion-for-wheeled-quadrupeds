# Phase 6b: student pipeline after the P6 teacher

## What the P6 teacher showed

| Flat-easy exam (final) | Value | Bar to raise | |
|---|---|---|---|
| Relative error | 7.9 % | < 15 % | pass |
| Absolute error | 0.35 m/s | < about 0.45 | pass |
| Falls | 14 % | < 6 % | **fail** |

The cap stopped at 4.65 m/s on flat and 4.86 fleet-wide because of falls, not speed
or accuracy. Two likely causes:

- **Speeding up:** a 0 → 4.6 m/s step pays no tracking reward until the robot gets
  there, so the policy accelerates as hard as it can and pitches over.
- **Pushes at speed:** the PS push (150–250 N for 0.1 s every 5–10 s, about a 1.1 m/s
  kick) arrives just as often at 4.6 m/s.

The fall bar also counts every fall in a 30 s episode that has pushes and yaw moments,
which is much stricter than a pushless 100 m dash.

## What the distillation can and cannot do

DAgger distillation is pure imitation (`policy_gradient=False`), so the student
copies the teacher and cannot get faster than it. The student goes past its teacher in
the **fine-tune**, where PPO is on and the teacher only guides.

## Changes (new files only; observations, actions and networks unchanged)

| # | Change | File | Stage |
|---|---|---|---|
| 1 | Forward tracking rewards follow `twist_ref`, the command rate-limited to 3 m/s² up and 4 m/s² down. The policy still observes the raw command, so no deploy change is needed. | `mdp/phase6b_commands.py` | fine-tune |
| 2 | PS push made speed-aware: above 3.5 m/s commanded (fully at 5 m/s), pushes are up to 2× rarer and range 75–250 N instead of 150–250 N. The full 250 N push is still drawn. Unchanged below 3.5 m/s. | `mdp/phase6b_events.py` | both |
| 3 | Exam fall bar above 3.4 m/s: raise below 10 % (was 6 %), lower above 20 % (was 15 %), hard drop above 30 % (was 25 %). Accuracy bars unchanged. | `config/dhav1w/phase6b_env_cfg.py` | both |
| 4 | Distillation ceiling: every cell stays at or below the teacher's grid. Early DAgger falls can lower a cell and it climbs back, but never past the speeds the teacher earned. | `mdp/phase6b_curriculums.py`, `phase6b_rl_cfg.py` | distill |
| 5 | Longer stages: distillation 4000 iterations (was 3000), fine-tune 8000 (was 6000), with fall-adaptive guidance (bc 0.5 → 0.05). | `config/dhav1w/phase6b_rl_cfg.py` | both |
| 6 | `XT6B_GAIT_W` env var sets the `adaptive_gait` weight (default 0.75, as in P6). | `phase6b_env_cfg.py` | fine-tune |

Tasks: `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase6b-Student`, `...-Phase6b-Student-Finetune`
and `...-Phase6b-Teacher` (optional teacher refresh, resumed from the P6 teacher, 3000 iterations).
They are registered from `phase6_tasks.py`.

## Running (mars, in tmux)

```bash
cd ~/manit_interiit/high-speed-locomotion-for-wheeled-quadrupeds && source /home/mars/venvs/dhav/bin/activate
bash scripts/train_phase6b_student.sh 2>&1 | tee ~/p6b_student.log
```

The script picks the newest `*_p6_teacher/model_N.pt`, runs both test suites, then
distils and fine-tunes. `SKIP_DISTILL=1 STUDENT=<model.pt>` runs only the fine-tune.

## What to watch

| Tag | Good sign |
|---|---|
| distill: `speed_levels/ceiling_max` | about 4.86 (the teacher's grid) |
| distill: `speed_levels/cap/flat/easy` | back at the teacher's 4.65 within about 1000 iterations |
| fine-tune: `speed_levels/cap/flat/easy` | past 5.0 |
| fine-tune: `flat_easy/atcap_fall_frac` | under 0.10 |
| fine-tune: `flat_easy/atcap_abs_err` | under about 0.5 |
| fine-tune: `distill/bc_coef` | settles near 0.05 unless falls rise |
| `twist_ref/ref_gap_x` | small (how much the ramp holds the reward back) |

## Honest limits

- The looser fall bar lets caps climb with more falls *in training*. The evaluation dash
  has no pushes, so check real fall rates with `eval_course_dhav1w` before submitting.
- If the fine-tune's flat cap stalls again with low falls but growing absolute error, the
  limit is propulsion. The next lever is `XT6B_GAIT_W=1.5`.
