# W3A @528 (25 Nov 2026)

Arm20g @395 -> W2A @469 (velocity tracking, command-relabelled distillation) -> W3A @528 (posture: wider stance + launch
nose-dip correction, distilled with BC + DAgger). One network, standard 360 -> 16 contract, no wrapper.

Files
- `model_528_jit.pt`: TorchScript policy (the file to evaluate). md5 c147d0378aee5adffd7a8f94c7838775
- `model_528.pt`: training checkpoint. md5 740b908c2f62b1991a0faea330e3a6c9
- `params/`: deploy.yaml (declared forward cap 6.0 m/s), env.yaml, agent.yaml (Arm20g run's params; same obs/action
  contract, kp/kd and actuator values as every Arm20g package)
- `params_cap7/deploy.yaml`: identical except lin_vel_x max 7.0. To test cap 7.0, copy it over `params/deploy.yaml`.

Evaluate (team script, branch deva-split-arch), e.g.:
```
bash scripts/eval_scenario_dhav1w.sh <path>/model_528_jit.pt --jobs 8
```

Our numbers (judge-style evaluator, measured leg curve, sensor noise on)
| | Arm20g @395 | W2A @469 | W3A @528 |
|---|---|---|---|
| tracking from standing, 3-5 m/s | ~+20 % | +0-5 % | within 2 % |
| launch nose dip (deg) | 11.4 | 11.0 | 6.4 |
| rear / front track while running (mm) | 275 / 317 | 276 / 322 | 327 / 346 |
| rear hip inward (deg) | 10.2 | 9.9 | 5.7 |
| battery /93, cap 6.0, 3 noise seeds | 74.0 | 73.7 | 73.7 (74 / 71 / 76) |
| self-contact cases /54, cap 6.0 | 7 | 0 | 2 |
| 100 m dash: cap 6.0 / 6.5 / 7.0 (s) | - / 17.64 / 17.85 | 18.02 / 17.73 / 17.68 | 18.21 / 17.90 / 17.79 |
| held speed at cap 7.0 (m/s) | 6.08 | 6.11 | 6.02 |
No battery has been run at cap 6.5 / 7.0 yet (dashes only).
