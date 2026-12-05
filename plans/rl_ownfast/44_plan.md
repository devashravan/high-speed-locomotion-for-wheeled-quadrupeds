# 44: follow-up to plan 43 on d1b @199 (5 Dec 2026; owner: "Yes, launch it"; reviewed by Codex)

## Why

Plan 43 (`43_results.md`) left three items:

1. **The launch dip did not move.** Diagnosis: training's dash cohort steps from the reset (no settled stand) to
   U(5.5, 6.5), so the evaluation and hardware launch (settled stand, step to 7) is rare.
2. **Every continuation lost mid-band tracking** (multi-seed rms 0.143 → 0.18-0.19), because the r5 mid band had no
   copy (`XT_R5_W` 0).
3. **C's randomisation package works** (loaded random-robot falls 12 → 6) but costs tracking.

## Changes

Launcher `scripts/rl_ownfast/r44_train.sh`; task Phase4-R43 plus the new options.

- **Launch cohort** (`XT_R43_LAUNCH_COHORT`):
  - dash profiles: 40 % step from the reset, 60 % "stand 2.0 s, then step" (rolling profile with roll speed 0 and a
    0.02 s final ramp);
  - dash goal U(5.5, 7.2);
  - dash share on flat tiles 0.20 → 0.30.
- **Launch release:** hinge weight 2 against the robot's standing pitch + 0.75°, capped at 2°. Copy ×0 on thigh / calf
  launch rows, ramped over 20 updates, mask held 0.2 s. The release is applied last (a minimum over factors), so it
  overrides the mid-band hold on launch rows.
- **Mid-band hold:** r5 rows 2.75-6 m/s with the teacher = d1b @199 itself and an identity calibration
  (`scripts/rl_ownfast/cal_identity.json`), weight 1. The label is exactly d1b's own action, so the hold preserves d1b's
  tracking (rms 0.143) rather than teaching a speed bias.
- **Std:** thigh / calf std ×1.3 (`XT_R43_STD_TK`), E3 only (Codex: isolate it).
- **Run:** warm start and anchor d1b @199, 400 updates, LR 2e-5.

## Arms (GPUs 0-3)

| Arm | Contents |
|---|---|
| E1 | launch package + mid hold |
| E2 | E1 + plan 43 C's package (leg_motor_dr, copy ×0.1 on randomised and loaded sprint rows, delay 0-25 ms) |
| E3 | E2 + thigh / calf std ×1.3 |
| E4 | mid hold only (control for the tracking fix) |

## Gates (vs d1b @199)

- Launch dip ≤ standing pitch + 1°, crouch ≤ 2 cm, time to 2.4 / 4 m/s within 3 %, standing pitch / height unchanged.
- Multi-seed mid rms ≤ 0.16.
- 100 m at 0-20 ms on the four plants within 2 %.
- No new falls in the random robots, gate, grass, obstacles or payload.
- Choosing: among those that pass, the most robust in loaded random robots and grass.
