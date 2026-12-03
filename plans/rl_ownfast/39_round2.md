# 39, round 2 (4 Dec 2026, 00:20): why r14d is more robust, arm C, R33, launches

## The owner's request

r14d is clearly more robust on the sim-to-real cases. Take motivation from r14d and also improve on it.

## Finding 1: m22's sprint is keyed to the wheel speeds it observes

Probe: `eval_critic/wvel_wrap.py` adds a constant to the observed wheel velocities, in all 6 frames, only when the forward command is above 3. The table gives the 100 m time [s], seed 0, at 0 / 20 ms. In the probe columns, * marks a self-contact.

| plant | m22 | m22 +4 rad/s | m22 +8 rad/s | r14d |
|---|---|---|---|---|
| nominal | 16.53 / 17.39 | **16.23 / 17.12** | 16.96* / 17.41 | 16.84 / 16.43 |
| D33 | 31.00 / 26.45 | 17.85 / 18.38 | 17.10 / 18.06 | 18.8 / 18.2 |
| N33 | 24.32 / 19.79 | 17.71 / 18.26 | 17.09 / 18.10 | 18.3 / 17.6 |
| N35 | 19.09 / 18.36 | 16.93 / 17.85 | 16.87 / 17.90 | 17.7 / 17.0 |

At cmd 6 on D33, +4 raises the held speed from 4.15 to 5.93 m/s and the thigh rate from 2.1 to 4.8.

On the cases where r14d won, at 0 ms unless stated (m22 / m22 +4 / r14d):

| case | m22 | m22 +4 | r14d |
|---|---|---|---|
| wheel damping ×2 | 19.20 | **16.67** | 17.59 |
| sensor 10 ms + actuator 20 ms | 19.36* | 17.62 | 16.67 |
| no-load −20 % | 25.20 | 21.23* | 19.71 |
| kd ×0.7 at 20 ms | 19.91 | 19.12* | 16.71 |
| combo at 20 ms | 18.36 | 18.21 | 17.61 |

**Reading:**
- The wheel key explains most of m22's wheel-loss fragility and about half of the sensor-delay gap.
- It explains little of the low-kd, battery-sag and combo gaps.

## Finding 2: what r14d's training has that m22's does not

From `scripts/rl_ownfast/r9t_train.sh`, which is r14d's launcher.
- **PD-gain randomisation:** XT_R1_KP_LO / HI 0.85 / 1.15 on half the robots.
- **The flipped braking law in training:** XT_R1_FLIP = 1.
- **Delay weighted to the hardware's expected 15-20 ms:** XT_B_LAGS 0,2,3,4,6 at 0.25 / 0.15 / 0.2 / 0.25 / 0.15. m22's lineage uses 0,2,4,6 at 0.2 / 0.2 / 0.3 / 0.3.
- **Per-delay calibrated mid-speed teacher rows** (r5 / r7t), which give r14d's 0.04 m/s mid rms at 20 ms.
- **No sprint rule keyed to wheel speed.** r14d's sprint teacher acts on the command.

These ingredients move into W3 / W4 for the m22 line: kp / kd DR, the flip law, delay weighting, and per-delay mid rows.

## Codex round 2 (`39_discussion_codex_r2.md`), accepted

**Arm C, W1.**
- Teacher: m22 + wheel offset +4 rad/s.
- Labels: on flat, straight, unloaded rows at cmd > 5.5, on the slow plant only. Hedge rows (free spin > 35) are excluded (`XT_W33_FLAT_SLOW`).
- Weight 1, tapered from iteration 400.
- Same seed and copy settings as arms A and B.

**Diagnosis.**
- Replay the mm_* cases on m22, m22 +4 and r14d.
- Whatever the wheel key does not explain goes to W3.

**R33 (r14d track).**
- r14d @89 with wheel_plant at the endpoint from the first update.
- Trained with r14d's own trainer.
- Old-wheel teachers are off. The per-delay top teacher never fires, and the mid rows are PPO-led. The anchor is r14d.
- 120 updates.
- Loaded-stop and contact fixes come later, separately.

## Launches (GPU 2, CUDA_DEVICE_ORDER=PCI_BUS_ID)

- **w33a / w33b / w33c:** 500 updates from m22 @5342 (iterations 5342 → 5842). About 20 s per iteration with all three running.
- **Deviation from Codex round 2:** C runs concurrently, not queued. It slows A and B by 37 %, but total throughput is 10 % higher and everything finishes in about 2.7 h.
- **R33:** queued for the first free slot (`arpit_r33`). The W2 loaded-stop pilot comes after it, because its brake-and-hold teacher still has to be built and qualified closed-loop.
- **Screens:** `scripts/rl_ownfast/w33_screen.sh`, at 5450 / 5600 / 5700 / 5800 / 5842. Each covers the w_* wheel plants plus a nominal retention gate. The full battery runs at 5842.
