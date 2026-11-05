# Experiment summary: 1–2 Nov 2026

**Setup:** DHAV-1W high-speed task, RTX 3050 6 GB, 1024 robots, rsl_rl PPO,
seed 1. Eval in plain MuJoCo with forward commands on flat and uneven ground.

## Exp 0: Company baseline (`final.pt`)

- ~0.98 m/s at a 1.0 m/s command, body at 0.43 m, no falls. Legs trot rather
  than roll.
- Confirms the eval pipeline works.

## Exp 1: Dual-history v1 + two-stage curriculum: failed

- Robot fell right after spawning. Episodes lasted 23–45 of 700 steps, and
  terrain level stayed at 0.
- Cause 1: bump height set to 0.5/0.75 m instead of 0.05/0.075 m, on 30% of
  the map. Fixed.
- Cause 2: the velocity estimator's optimiser also updated the policy's
  encoders, bypassing PPO's step limit. Fixed in v2.
- Says nothing about the architecture.

## Exp 2: A vs C1 vs C2, 500 iterations

- A = baseline MLP. C1 = dual-history v2. C2 = C1 + observation normalisation.
- A ≈ C1: both reach ~1.0–1.1 m/s at a 1.5 command with no falls. No benefit
  from v2 yet.
- C2 failed in training. Normalisation dropped.
- **Key finding:** the speed limit was stuck at 0.5 m/s in every run.
  Promotion needs 12 m of travel, but 0.5 m/s × 14 s gives at most 7 m.

## Exp 3: Tracking-based speed curriculum (`st_A`, baseline MLP)

- Speed limit rises by 0.1 m/s every 50 iterations while error is ≤ 20% and
  survival ≥ 80% (after Margolis et al. 2022).
- Balances by ~600 iterations. The limit climbs from ~1050: 0.5 → 2.2 m/s by
  2000, with ~15% tracking error.
- Actual speed near the limit is estimated at ~1.5–1.7 m/s.
- Over the last 200 iterations, survival fell from 93% to 79% and action noise
  rose, as speed and terrain difficulty climbed together. The limit stalled at
  2.2. `model_1800` may be safer to submit than `model_1999`.

## Exp 4: Same curriculum with dual-history v2 (`st_C1`)

- At iteration 800 it's slightly ahead of A: survival 96% vs 87%, error 21%
  vs 24%. The final result is pending.

## Other findings

- `deploy.yaml` records the forward range as [−0.5, 0.5] (out of date). Ask
  xTerra whether their evaluator reads it.
- v2's long encoder misses the newest 2 frames (40 ms). Future fix: stride 3
  or 52 frames.
- Two comments in `phase1_highspeed_env_cfg.py` are wrong (speed range, and
  bump height growing with difficulty).
- About 2.7 s per iteration plugged in vs 11 s on battery. Runs die if the
  laptop sleeps. When resuming, `MAX_ITER` counts additional iterations.

## Next steps

1. Dash test of `st_A` 1800/1900/1999: 50 s runs at 1.5–3.0 m/s, with and
   without 10 kg. Submit the fastest checkpoint that never falls.
2. Finish `st_C1` and compare it with A.
3. Resume the better run to 3000. Consider removing the 2 m drop tiles to stop
   the late falls.
