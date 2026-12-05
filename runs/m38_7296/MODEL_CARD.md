# m38 @7296 (5 Dec 2026): sim-to-real fine-tune of m36b @6997

**Status:** best trained candidate as of 5 Dec evening; not yet the submission (submission/ is still m36b @6997).

## What it is
- Start: m36b @6997. Same task, rewards, copy-loss recipe (TrackBCPPO) and contract as m36b: 50 Hz, 360-dim
  6-frame history, kp 40 / kd 1 legs, wheel kd 0.5 velocity mode, `deploy.yaml` unchanged (md5 b3ab10a6).
- 300 updates, LR 1e-5, saves every 50 (7000 ... 7296). Stage file `params/m38.env`.
- Teacher `g04`: m36b with the two front thigh targets offset by -0.04 rad, gated by the forward command (0 below
  5.0 m/s, full from 6.5 m/s). Chosen with Steer-Search-Distil (SSD): steer = a mirror-symmetric constant joint-target
  offset; search = one-parameter grid on common random numbers over rear +0.06/0.08/0.10/0.15, front -0.03/-0.04/-0.07
  and front+rear, gated on self-contact, speed and wheel gap (rear offsets rejected: calf-hip contact under kp x1.2);
  distil = this run. The constant f04 offset folds exactly into the output bias (`ff04`, kept only as a teacher).

## Why
m36b's main sim-to-real failure: same-side front/rear wheel contact (centre gap < ~172 mm) under double missed ticks,
drifting delay, delay jumps and kp x1.2. The front-thigh offset widens the same-side gap at speed.

## Results (fresh seeds 10000-10059, cmd 7, W34, measured leg curve, mirrored braking; failures / 240 = 60 x 4 tasks)
| condition | m36b | m38 |
|---|---|---|
| nominal | 0 | 0 |
| drift 0-20 ms | 81 | 6 |
| delay jump 6 -> 20 ms | 56 | 0 |
| two missed ticks | 34 | 9 |
| kp x1.2 | 52 | 30 |
| two-tick delay | - | 9 |
| kp x1.2 + kd x1.2 | - | 13 |
| battery sag (realsag) | - | 0 |

Teammate-suite cells as distributions (36 seeds x dash / uneven, failures / 72): drift 6-30 ms 50 -> 12; 5 % lost
commands 12 -> 10; wet grass mu 0.2 9 -> 5; grip step 0.5 -> 0.2 10 -> 9.
Other checks (12 seeds x 4 tasks): IMU mount tilt / filter lag / acceleration tilt, 45 / 55 Hz loop, joint friction,
joystick cells under drift, 10 kg payload, reverse at cruise (5/24 -> 1/24), stick past the clip: 0 failures or better
than m36b. No action buzz (lag-1 autocorrelation of action steps +0.41 ... +0.86).

Speed (W35, 3 seeds, held = mean of the last 8 s of 20 s): cmd 7 peak 6.28 / held 6.17 m/s at 0 ms, 5.76 / 5.64 at
20 ms. Command tracking: held 4.72 at cmd 5, 5.34 at cmd 6 (under-tracks m36b-like by 0.3-0.7 m/s).

## Known limits
kp x1.2 (30/240, nose-over flips); 10 cm kerb at 2 m/s (stall) and 10 kg front load braking from 4 m/s (fall), as
every model of the line; wet grass on bumps ~1 in 7; loses 0.5 m/s held at cmd 7 with 20 ms delay.
