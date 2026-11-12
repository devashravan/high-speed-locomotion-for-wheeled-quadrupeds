# Changes: Phase 7b → Phase 8 (`p8_4400`)

Full design and reasoning: `docs/phase8.md`. Code: `xterra_loco/mjlab/tasks/velocity/mdp/phase8.py`,
`config/dhav1w/phase8_env_cfg.py`, `phase8_rl_cfg.py`, `phase8_tasks.py`, `scripts/train_phase8.sh`,
checks in `scripts/test_phase8.py`.

## Why Phase 8

Phase 7b (`model_9999`) reached 5.0 m/s but drifted in yaw, fell at speed and left 21 of 36 speed cells at
the 0.5 m/s floor. Causes found:

| Problem in 7b | Cause |
|---|---|
| Flat speed limit fell from 5.0 to 4.5 | 24 m tiles: at 5 m/s the robot is on another tile within ~2.5 s, and its falls there were charged to flat |
| 21 / 36 cells stuck at the floor | the exam scored `|target − v|` while the full-stick lane showed a 4–5 m/s stick, about 100 % error at a 0.5 m/s limit |
| 6.5 °/s yaw drift on a straight dash | 45 % of segments had a heading controller correcting yaw for the policy |
| Falls on steps and with payload at speed | bound gait pitches the body; CaT was halved at speed |

## What changed

1. **Imitation, then relaxation, of a trot** (Jin et al. 2022, IRRL). A hand-designed diagonal trot
   reference (stance legs sweep backwards at the speed the wheels cannot supply above 3 m/s, stride up to
   0.40 m, clock 2–4 Hz). `gait_imitation` 3.0 → 0.75 and `gait_clock_contact` 1.0 → 0.5 between
   iterations 1000 and 2500, while `energy_eff` 1.0 → 1.5 and `cot_excess` −0.1 → −0.4.
   The gait clock `[sin, cos]` is a policy input and is built into the TorchScript export.
2. **Speed target = limit of the tile under the robot** (not the spawn tile). The exam scores only the
   shortfall against that target, plus falls.
3. **Straight-line hold:** 30 % straight segments `(vx, 0, 0)` with no heading controller,
   `straight_line_hold` +2.0, `straight_yaw_rate` −2.0; heading-controller share 45 % → 25 %.
4. **13 terrain types** (was 9): washboard, rubble, side_slope, ridges added; obstacles to 18 cm.
5. **Stability:** CaT at full strength at speed, stronger pushes at speed, leg gain and motor-strength
   randomization, velocity kicks every 6–12 s.

## Outcome

Most stable model so far (4 falls in 70 sprint runs, none on flat, waves, perlin, rubble or side slope),
4.5 m/s on flat at a 6 m/s stick. Main remaining flaw: heading change of 42–78° on straight flat sprints;
addressed in `runs/p8_4400_mirror` and `runs/p10_400`.
