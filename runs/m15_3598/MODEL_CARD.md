# m15 @3598 (1 Dec 2026), candidate, not the submission

One trained network, no wrapper. Copy student of m14 @3289 with a sprint rule teacher:
- above 5 m/s the leg actions come from m14 shown its wheel speeds 4 rad/s higher;
- the rear-knee stroke is 10 % longer;
- the wheel commands stay m14's own, with the wheel speed target capped at 41 rad/s;
- a braking ramp keeps the stop from top speed gradual.

Same recipe as m14: 310 updates, 4096 environments, copy weight 1000, learning rate 2e-5.

## Files
- `final.pt`: TorchScript policy (360 → 16), md5 58d5b1f0f8d47d34991d2da6381291f4
- `final_weights.pt`: training checkpoint `model_3598.pt`, md5 83fbefaaa770c39033a32ea3f6ef7dd2
- `deploy.yaml`: same as the m14 submission (lateral limit ±1.0; gains and actuator values unchanged)
- `agent.yaml`: training configuration of the run

## Measured against m14
Team evaluator, measured leg curve, flipped braking, sensor noise on, 36 seeds.

| | m14 @3289 | m15 @3598 |
|---|---|---|
| Peak, 0 / 10 / 20 ms delay | 6.48 / 6.53 / 6.36 m/s | 6.65 / 6.72 / 6.45 m/s |
| 100 m, 0 / 10 / 20 ms | 17.31 / 17.02 / 17.36 s | 16.91 / 16.63 / 17.22 s |
| Same-side wheel gap, 0 / 10 / 20 ms | 288 / 259 / 246 mm | 298 / 269 / 247 mm |
| Wheels asked ≥ 95 % of limit, longest burst, top speed | 27.5 %, 42 ms, 41.2 rad/s | 25.4 %, 43 ms, 41.4 rad/s |
| Knees / thighs asked ≥ 95 % | 53.3 / 16.1 % | 62.3 / 29.3 % |
| Launch dip, sprint pitch | 3.8°, −2.0° | 3.8°, −2.5° |
| Obstacle group | 96 / 108 | 97 / 108 |
| 10 kg payload group | 21 / 21 | 21 / 21 |
| Pushes + sim-to-real (3 seeds) | 96 / 102, no fall | 79 / 102, no fall |
| 100 m at 30 ms delay | 18.84 s | 19.41 s |

**The 23 push and sim-to-real failures:**
- 18 are side pushes at top speed that do not meet the battery's relative recovery tolerance.
- 5 are self-contacts: kp × 1.2 on all 3 seeds, and 30 ms delay on 2 of 3 seeds.

**Not measured on m15:** combined velocity commands, slopes and the full command list, low friction, football pitch.
