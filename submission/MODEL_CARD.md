# Model card — DHAV-1W high-speed locomotion (Phase5 student, fine-tuned)

Replaces the previous submission, Phase3 `model_7299` (`runs/p3_s3/`,
still in git history at commit `4f67679`), which it beats on our evaluation
battery (table below).

## Policy

- **Run:** `2026-11-06_00-24-51_p5_student_ft`, checkpoint `model_3999`
  (mars: `logs/him_rsl_rl/mjlab/dhav1w/highspeed/`).
- **Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase5-Student-Finetune`
  (`XT_STAGE` default 7, `XT_X_MAX` default 6.0).
- **Model:** `xterra_loco.mjlab.rl.teacher_student:StudentModel`, a blind
  proprioceptive student (24-frame history, 392-d actor input, 16 actions).
- **Lineage:**
  1. Phase4 privileged teacher (`p4_teacher`, model_2999).
  2. Phase5 teacher: `--resume_from` the Phase4 teacher, iterations 3000 to 5998
     (speed cap 4.0 to 5.8 m/s; gait penalties fade out above 3.0 m/s command;
     `beyond_roll_speed` reward). See `docs/phase5_high_speed.md`.
  3. Phase5 student: DAgger distillation from the Phase5 teacher `model_5998`
     (2500 iterations).
  4. This policy: PPO fine-tune of that student (`--warm_start` from `model_2499`,
     4000 iterations, teacher still `model_5998`).

## `final.pt` is TorchScript

`final.pt` is the trainer's own deployment export (`model_3999_jit.pt`, written
by the runner next to the checkpoint): input the flat actor vector that
`deploy.yaml` describes, output the 16 actions. `torch.jit.load` is all that is
needed; `scripts/sim2sim_mujoco_dhav1w.py`, `scripts/eval_policy_dhav1w.py`,
`scripts/custom_eval_dhav1w.py` and `scripts/eval_course_dhav1w.py` load it
directly. (`scripts/export_policy_jit.py` cannot re-export a `StudentModel`
checkpoint; it only builds `EstimatorMLPModel`.)

## `deploy.yaml`

Byte-identical to the run's `params/deploy.yaml` except
`twist_command.lin_vel_x`: the trainer records the curriculum's starting box
`[-0.5, 0.5]`; it is set to **`[-1.0, 4.0]`**.

- The run's speed curriculum ended at a cap of 5.7 m/s (reverse capped at 1.0).
- 4.0 is used instead of 5.7 because it gives this policy's best speed in sim2sim:
  commanded 4 / 5 / 6 m/s gives 3.89 / 3.84 / 3.71 m/s steady on flat ground
  (100 m dash 26.5 / 26.8 / 29.5 s). Asking for more than the gait can deliver
  makes it slower.

## Evaluation (noise-free MuJoCo sim2sim through `deploy.yaml`)

`scripts/custom_eval_dhav1w.py` (our stand-in battery, 46 scenarios):

| Category | This policy | model_7299 (current `submission/`) |
|---|---|---|
| **Total** | **85.8** | 81.9 |
| Safety gate | PASS | PASS |
| Forward speed | 98 | 96 |
| Stability (no falls) | 100 | 100 |
| Controllability at speed | 80 | 71 |
| Uneven terrain / obstacles | 83 | 81 |
| Cost of transport | 28 | 29 |
| Low-speed tracking | 91 | 83 |
| Payload + COM shift | 72 | 56 |
| Push recovery | 95 | 92 |
| Sim-to-real robustness | 81 | 74 |
| No self-collision | 100 | 100 |

Flat speed (100 m dash from standing, full stick): top 3.91 m/s, steady 3.89 m/s
at 4.0 command (model_7299: 3.77 m/s steady, 28.8 s).

Continuous obstacle course (`scripts/eval_course_dhav1w.py`, corridor at 1 m/s,
seeds 0-2, 1-5 m/s): 10/15 runs finished; the only policy tested that finishes
at 5 m/s (2/3). model_7299: 5/15.

Reports: `analysis/custom_eval/submission_p5ft/`, `analysis/flat_speed/`,
`analysis/hs_dhav1w_course_c1*/`.

## File hashes (SHA-256)

| File | SHA-256 |
|---|---|
| `final.pt` | `01a07c8626a875ae64951127b23476bfe6d847bd502786fafade98d1e6872a6b` |
| `deploy.yaml` | `4d2c5686742c380bacdb735e7ee7ef6dddb302123ec6e81766ec39c1411927df` |
| `agent.yaml` | `64e39a4fa70427bfcb4f1652a05a7aa3e5f0b1debcb100041ad8b3dc0442e43d` |
