# rl_ownfast speed stage r4s (30 Nov 2026, 05:25)

Owner: raise the peak speed, also at 0 ms delay, without degrading the gait. Codex unavailable (usage limit until
08:44); the trainer passed a CPU smoke test and the owner approved the launch with the s3b teacher.

No-training probes on r3a @89 (flipped law, noise, 6 seeds per delay; pwrap.py / eval_critic/lag_wrap.py):
| variant | held 0 ms | t100 0 ms | held 20 ms | min wheel gap 0 ms | ripple | max roll |
|---|---|---|---|---|---|---|
| base r3a @89 | 6.02 | 17.82 | 6.16 | 285 | 0.034 | 4.1 |
| s3a: rear fold 0.12, front knee -0.025 | 6.06 | 17.83 | 6.28 | 295 | 0.045 | 5.4 |
| s3d: fold, rear thigh +0.01, rear knee +0.02, front knee -0.025 | 6.11 | 17.70 | 6.26 | 288 | 0.043 | 4.9 |
| s3b: rear fold 0.12, rear knee +0.02 | 6.14 | 17.64 | 6.26 | 280 | 0.044 | 5.1 |
| leg lag 0.3 / 0.5 / 0.7 | 5.79 / 5.22 / 3.21 | slower | contacts at 20 ms | - | - | - |
Leg lag is dead. s3b is the best 0 ms lever: +0.12 m/s held, -0.18 s over 100 m, no contacts, wheels > 40 rad/s 1 %.

r4s: base and BC anchor r3a @89; all r3 settings (arm A: sprint thigh / knee hold 0.35, wheel cap 40); sprint
teacher = pwrap(r3a @89, "kff=0,gate=5:6,wg=30:36,kfr=0.12,rc=0.02") as training target on flat, unloaded rows whose
six history frames all command straight > 5 m/s (weight 1, 30-update blend); rl/r4_bc.py, scripts/rl_ownfast/r4s_train.sh.
Expect a partial copy (the repo measured ~0.6 for flat-only teacher rows).
Screen (checkpoints 50 / 70 / 89): held and t100 at 0 / 15 / 20 / 30 ms vs r3a; gait: ripple, roll, foot peak load,
wheel gap; wheels > 40 rad/s; obstacles, pushes, stance and low speed not below r3a.
