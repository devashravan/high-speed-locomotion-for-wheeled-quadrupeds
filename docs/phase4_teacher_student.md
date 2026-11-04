# Phase 4 — privileged teacher → blind student

Phase 3 trains one blind policy with PPO: an MLP actor on 6 frames of
proprioception plus a learned velocity estimate, with a privileged critic.
Phase 4 adds a **teacher** that sees what the simulator knows, **distils** it
into a **student** that sees only the deploy observations (over a longer
history), and trains both with **left-right symmetry augmentation**.

Code: `xterra_loco/mjlab/rl/teacher_student.py`, `rl/symmetry.py`,
`tasks/velocity/config/dhav1w/phase4_env_cfg.py`, `rl_cfg.py` (Phase4 section).

## Architecture

```
                    newest 6 frames (360) ─┬──────────────► ┐
 actor vector ──────┤                      └► estimator ──► v̂ (3)  ├─► MLP[512,256,128] ─► 16 actions
 (60 × H, blind)    │                                              │     (+ wheel feed-forward)
                    │   TEACHER: z  = MLP(critic 414 + privileged 18) ─► z (32) ┘
                    └─► STUDENT: ẑ = Conv1d over H frames (no command terms)  ─► ẑ (32) ┘
```

* The first 363 inputs of the policy head are exactly Phase 3's, so a Phase 3
  checkpoint warm-starts the teacher with the z columns at zero: at iteration 0
  the teacher **is** the Phase 3 policy (checked by `scripts/test_phase4_models.py`).
* **Teacher privileged input:** the critic group (true velocity, 187-ray height
  scan, wheel contacts and forces, per-wheel terrain patches) plus a new
  `privileged` group: payload/COM/inertia (8), wheel friction (4), and the
  external wrench on the base — PS push and yaw moment (6).
* **Student:** the same head, initialised from the teacher. ẑ comes from a
  temporal-conv encoder over `XT_STUDENT_HISTORY` frames (default 24). It is
  stateless, so the export keeps the evaluator contract: a flat term-major
  `60 × H` vector in, 16 actions out. Only `history` in `deploy.yaml` changes.
* **Symmetry:** every PPO mini-batch is doubled with its mirror image
  (FL↔FR, RL↔RR, hips negated, vy/ωz/roll negated, scan grids flipped), so the
  policy learns a left-right symmetric gait. Disable with `XT_SYMMETRY=0`.

## Training (GPU machine)

Same launcher as Phase 3 (`scripts/mjlab/train.py`); `XT_STAGE` (default 7)
selects the Phase 3 reward/DR stage for all three tasks.

**1. Teacher** — PPO, warm-started from the Phase 3 policy:

```bash
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Teacher \
  --num_envs 1536 --device cuda:0 --max_iterations 3000 --logger tensorboard \
  --run_name p4_teacher --warm_start runs/p3_s3/model_7299.pt
```

Watch `Loss/symmetry` and the stairs terrain level. The teacher should overtake
Phase 3 on stairs (backward included) because it can see the risers.

**2. Student, distillation (DAgger)** — the teacher checkpoint goes in `XTERRA_TEACHER`:

```bash
XTERRA_TEACHER=logs/.../p4_teacher/model_3000.pt \
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Student \
  --num_envs 1536 --device cuda:0 --logger tensorboard --run_name p4_student
```

At the first step the student copies the teacher's head, estimator, action std
and critic; only the history encoder starts fresh. Rollouts mix in teacher
actions (β 0.5 → 0 over 500 updates); the loss is
`|a_student − a_teacher|² + |ẑ − z|²`. Watch `Loss/distill/behavior` and
`Loss/distill/latent` fall, and reward climb back towards the teacher's.

**3. Student, PPO fine-tune** — closes the gap between what the teacher sees
and what the blind student can infer:

```bash
XTERRA_TEACHER=logs/.../p4_teacher/model_3000.pt \
python scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Student-Finetune \
  --num_envs 1536 --device cuda:0 --logger tensorboard --run_name p4_student_ft \
  --warm_start logs/.../p4_student/model_2500.pt
```

PPO plus symmetry, with a BC pull towards the teacher that decays from 0.5 to 0
over 1500 updates.

Memory: the student stores 24 frames (1440-d) per transition instead of 360.
If a 6 GB card runs out, lower `--num_envs` or set `XT_STUDENT_HISTORY=16`.

## Submitting a student

The trainer writes `model_<N>_jit.pt` (TorchScript) next to every student
checkpoint. Submit that file together with the run's `params/deploy.yaml` and
`params/agent.yaml`:

```bash
cp logs/.../p4_student_ft/model_<N>_jit.pt submission/final.pt
cp logs/.../p4_student_ft/params/deploy.yaml logs/.../p4_student_ft/params/agent.yaml submission/
scripts/eval_hs_dhav1w.sh submission/final.pt
```

`scripts/export_policy_jit.py` rebuilds only Phase 3 actors from a state dict,
so use the trainer's `_jit.pt` for Phase 4. The teacher writes no `_jit.pt`,
because it cannot be deployed.

## Checks

```bash
python scripts/test_phase4_models.py
```

This checks that the teacher and student warm starts reproduce Phase 3 exactly,
that the student TorchScript matches the eager model, and that the action mirror
is correct.

## Tuning notes

* `latent_dim` 32, conv `(64,64)/(5,3)/(2,1)`, `XT_STUDENT_HISTORY` 24: these
  are starting points. A longer history helps on stairs (a riser takes about
  0.3–0.5 s to cross).
* If the student plateaus well below the teacher, the teacher is probably
  relying on something the student cannot infer. Remove that term from
  `privileged_groups` (for example drop `"critic"`, which holds the height scan)
  and retrain the teacher.
* `foot_contact_forces` is a world-frame force mirrored as if yaw were zero.
  It only reaches the critic and the teacher encoder, never the deployed student.
