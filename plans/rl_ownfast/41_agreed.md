# 41: agreed plan, robustness randomisation on top of m36b @6997 (Claude + Codex, 5 Dec 2026)

## Sources

- Facts: `41_facts.md` (limit battery, paired Monte Carlo, the owner's motor-load analysis, knee speed against command).
- Claude's proposal: `41_dr_m36b_claude.md`. Codex's independent plan, as returned, is summarised below.

## Agreed: change

1. **Leg PD gains.** 70 % of the robots draw kp ×U(0.75, 1.20) and kd ×U(0.70, 1.30), one value per robot, ±5 % per
   joint. The other 30 % are nominal reference robots.
   - kp range: Claude proposed 0.75-1.15, Codex 0.80-1.20.
   - Low kp switches the bounding gait off at about 0.7. High kp predicts self-contact failures. Low kd causes
     contacts at 20 ms.
2. **Supply sag.**
   - 50 % of all robots (inside the randomised group) get a speed-axis factor U(0.85, 0.95) on every motor.
   - Legs: `velocity_limit_motor`, so the measured curve and the knee's zero-torque speed shrink. Wheels: the no-load
     speed after `wheel_plant`, at the plant's damping, so the free spin really drops.
   - Range: Codex's choice; the owner estimates about 10 % sag at dash current.
3. **Leg torque derate.** 25 % of all robots, `saturation_effort` ×U(0.80, 1.00).
4. **How the draws are applied.**
   - One reset event, `leg_motor_dr`, after `leg_motor_law` (which with `exact_frac 1.0` restores nominal motors) and
     after `wheel_plant`.
   - Values are written from the nominal or freshly written base, so nothing compounds across resets. Writes are
     indexed and in place, because fused actuator params are views.
5. **Copy loss.**
   - Lambda stays 1000, anchored to m36b.
   - On sprint rows of randomised robots only, the copy weight is ×0.1, so PPO adapts the gait there. Stand and rest
     rows keep their anchor. Drifting-delay rows are not double-suppressed.
   - The flag follows the m22 `xt_jit` path. The first step after a reset counts as unflagged.
6. **Delay mix.** 0 / 10 / 15 / 20 / 25 / 30 ms at 20 / 15 / 20 / 30 / 10 / 5 %. Contacts start at 30 ms, so its share is
   cut. Drifting delay (m22's b4, absolute redraw 0-20 ms) on 20 % of robots.
7. **Rear-knee overspeed.** Tested as its own arm because it may cost speed.
   - A squared hinge on |rear knee speed| above 0.95 × the robot's zero-torque speed (shrinks with sag), on rows
     commanded above 5 m/s, weight 0.5, ramped in over 40 updates.
   - It is separate from `_m2_knee`, which penalises knee extension above 11 rad/s at weight 0.25 and is kept as is.
8. **Hardware command, not a deploy change.** deploy.yaml stays fixed. The test-day command is chosen from the measured
   knee speed against command and from bus-voltage telemetry.
   - On m36b, command 5 keeps the rear knee under no-load (held 4.8 m/s). From 5.5-6 it crosses no-load.

## Agreed: do not change

- **Sensor delay through the observation manager.** Its unit is 20 ms, which misses the 5-15 ms range and compounds the
  actuator lag. Kept as an eval gate (`olat`).
- **Rolling resistance and soft ground.** Screen them first; the venue surface is unknown.
- **Heavy thermal derating in sprint training.** Static torque scaling covers reduced authority. Thermal behaviour needs
  a repeated-dash validation instead.
- **Sensor noise and bias, wheel band (33-35 + 15 % hedge), payload.** Kept; their effects are small or already covered.
- **The contract:** actor observations, network, gains in deploy.yaml, action scales.

## Run (decisions where the two plans differed)

- **Full resume** of m36b, as d1a did (m36 in this task kept its 0 ms speed over 200 updates). Codex proposed a warm
  start with a fresh optimizer.
  - The resume keeps the W33 critic warm-up (10 updates).
  - LR is forced to 1e-5 (Codex) instead of d1a's 2e-5.
- 200 updates, 4096 envs × 48 steps, checkpoints every 25.
- Three arms on three GPUs:
  - **e0, control:** no new randomisation, same delay mix. It measures drift from the task change, as Codex asked.
  - **e1:** randomisation (items 1-6).
  - **e2:** e1 plus the rear-knee hinge (item 7).
- Screens at 50 / 100 / 150 / 200 with `run_limits.py`: delay, kp, kd, sag, leg torque, the Monte Carlo, plus the
  four-plant dashes. The full battery runs on finalists only. Metrics-only outputs (disk).

## Gates (2 seeds; 6 for promotion)

- Nominal 100 m: within 3 % of m36b's 17.66 s (0 ms) and 18.87 s (20 ms), and no new contacts.
- Better than m36b on kp ×0.8 / ×0.7, kd ×0.7 at 20 ms, sag ×0.9 and combined delay.
- Monte Carlo (the same 120 robots):
  - fewer than 26 failures, at most 2 falls;
  - median t100 below 22.7 s;
  - held speed above 4.9 m/s.
- e2 only: rear-knee time past no-load below m36b's 16 % at command 7, for at most 0.3 s of nominal dash time.
- Finalist: the gate, sim2real, grass and slope batteries with no regressions.
