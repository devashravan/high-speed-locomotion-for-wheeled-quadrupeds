d2b @1240 (27 Nov 2026) - Objective D checkpoint WITHOUT the knee / tuck fix but with no known fall: better turning and mid-speed tracking than b1d_1076. Same contract, params = 1076's (limit 7.0), kp / kd unchanged. Evaluate model_1240_jit.pt.
Measured vs b1d_1076: peak 6.155 vs 6.146 (9 of 12 seeds >= 6.15 vs 5); yaw reached at 0.5 / 1 / 2 / 4 m/s: 98 / 93 / 85 / 78 % vs 91 / 73 / 57 / 72; command 5.0 -> 4.95 vs 4.63; command 1.0 -> 0.85 vs 0.79; survives the sprint -> reverse jump on 3 of 3 seeds.
Known gaps: overshoot at 20-30 ms action delay larger than 1076 (+0.2 to +0.7 m/s at commands 1.5-3.5); obstacle wheel-centre gap lowest of 54 noisy runs 166.2 mm vs 179.1; rear knee past its stop ~41 % of the time at a 4 m/s command (as 1076); its battery (86/93) was run without sensor noise.
f0044a0d8a83bf0172535f2542bb7cfc *model_1240_jit.pt
c6f9f839b300d9555489b333bc53b8b5 *model_1240.pt
