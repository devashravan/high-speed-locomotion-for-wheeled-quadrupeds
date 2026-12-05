# 46: reach high speed sooner from d1b @199 (5 Dec 2026; owner request; reviewed by Codex)

## Owner's direction

Keep d1b @199: it tracks better than E1, and simulated grass contacts are not a priority; generalise instead. Improve how
fast it reaches top speed, keeping its tracking, without degrading its launch dip or crouch.

## Facts

D33, command 7, step from a settled stand:

| | d1b 0 ms | d1b 15 ms |
|---|---|---|
| 0 → 2 m/s | 0.52 s | – |
| 2 → 3 m/s | 0.66 s | – |
| 3 → 4 m/s | 0.62 s | – |
| 4 → 5 m/s | 0.98 s | 0.62 s |
| 5 m/s → 95 % of held | 1.2 s | – |
| launch loss (t100 − 100 / held) | 1.37 s | 1.31 s |

- d1b is already the fastest launcher of every policy we have (r14d the same; m36b / e1 / m40 lose 1.72-1.75 s).
- Acceleration falls from about 3.8 to 1-1.5 m/s² at 2.5-3 m/s, where the wheels reach their free spin and the gait
  switches to bounding. d1b's dip is there (about 2.4 m/s).
- The launch is not power-limited: 3 → 6 m/s is about 310 J, against 1.1-1.2 kW.

## Changes

Task Phase4-R43 options; launcher `scripts/rl_ownfast/r46_train.sh`.

- **Acceleration window:** straight command ≥ 5 m/s, vx < 0.95 × command. It does not overlap the tracking test
  (mid band, commands < 5).
- **Acceleration reward:** clip(vx / command, 0, 1) in the window. Linear, so it keeps a gradient where the tracking
  kernels saturate. No bonus above 1.
- **Copy release:** thigh / calf ×0 in the window, ramped over 20 updates, held 0.2 s. Wheels and hips keep their copy.
- **No-regress hinges** (weight 4):
  - pitch above standing + 3.3° (d1b's own dip);
  - base below 0.40 m above the tile surface (d1b's launch minimum; flat tiles). A standing reference cached at the reset failed in the smoke test (spawn drop).
- **Tracking:** mid-band hold weight 3 (plan 44 weight 1 recovered half of the drift).
- **Launch cohort:** 60 % stand 2 s then step to U(5.5, 7.2), 40 % step from the reset.
- **Run:** warm start + anchor d1b @199, LR 2e-5, 300 updates.

## Arms (GPUs 0-3)

| Arm | Contents |
|---|---|
| F1 | acceleration reward weight 1 |
| F2 | acceleration reward weight 2 |
| F3 | F1 + wheel-spin guard (Codex) |
| F4 | mid-band hold only (control) |

## Codex review (adopted)

- Linear reward, no dv/dt reward.
- Wheel-spin guard as its own arm, replacing a wheel-release arm.
- Binding no-regress hinges.
- The window gated at command ≥ 5, so the hold and the release don't fight over the tracking rows.
- Launch-loss gate −0.15 s (−0.3 s is a stretch).
- Check the 4 → 5 m/s step at 15 ms and the gain under sag.

## Gates (vs d1b @199, same batteries)

- **Launch loss:** −0.15 s or better at 0 and 15 ms (stretch −0.3 s); time to 3 / 4 / 5 m/s / 95 % of held improves.
- **Held speed:** within ±0.05 m/s.
- **Tracking:** multi-seed mid rms at 0 ms ≤ 0.15.
- **Launch posture:** dip ≤ d1b + 0.2°, crouch ≤ d1b + 0.5 cm.
- **Robustness:** no new falls in random robots / gate / payload / grass; the gain holds under sag ×0.85-0.9.
