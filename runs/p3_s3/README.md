# p3_s3 / model_7299 — first policy that climbs stairs

Task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase3` at `XT_STAGE=3` (stair
stepping, see `CHANGES.md` § Stage 3), resumed from
`p3_s2/model_5800` and trained 5800 -> 7299 (2048 envs).

This is the submitted policy: `submission/final.pt` is the TorchScript export
of `model_7299.pt`. Two known problems remain (below).

| File | What it is |
|---|---|
| `model_7299.pt` | rsl_rl checkpoint, iteration 7299 |
| `model_7299_jit.pt` | TorchScript export (what `submission/final.pt` would be) |
| `params/` | deploy.yaml / agent.yaml / env.yaml it trained under |
| `tests/stairs_20steps.md` | 20-step staircases, 8 / 10 cm risers x 35 / 20 cm treads, 0 / 10 kg, 12 m top landing |
| `tests/obstacle_course.md` | `scripts/eval_obstacle_course.py`, one continuous course, 0 / 10 kg |
| `tests/flat.md`, `tests/payload.md` | flat 3 m/s, turn, 250 N push, 6 cm bumps |

## Measured (noise-free sim2sim)

Stairs, 1.5 m/s command, 20 steps:

| | model_5800 | model_7299 |
|---|---|---|
| 8 cm / 35 cm tread | 12 steps, then stuck | 20 (~8 s) |
| 8 cm / 20 cm | 2.5, stuck | 20 |
| 10 cm / 35 cm | 0 (slid off sideways) | 20 (~9 s) |
| 10 cm / 20 cm | 2.3, rocking | 20 |
| with 10 kg (all four) | — | 20 |

Front wheels leave each riser ~0.18 s apart (69–100 % of lifts > 0.15 s apart);
model_5800 lifted both within ~0.1 s (a hop). Every "FELL" in
`tests/stairs_20steps.md` is the robot driving off the end or the side of the
8 m wide top landing after the climb, not a fall on the stairs.

Obstacle course: passes flat, bumps, 3 x 10 cm steps, 10 cm hurdle, ramp to
60 cm, with and without 10 kg (model_5800 was stuck at the steps). Fails at the
60 cm drop: lands at 69.6 deg pitch without payload, flips (73 deg) with 10 kg.

Flat: 3.1 m/s, CoT 0.46, survives 250 N x 0.1 s.

## Known problems

- Left yaw drift on a straight command at 3 m/s: +0.086 rad/s (14.6 m sideways
  over 31 m). model_5800 +0.036, model_4299 / 5000 within +-0.03.
- 60 cm drop landing (above).
