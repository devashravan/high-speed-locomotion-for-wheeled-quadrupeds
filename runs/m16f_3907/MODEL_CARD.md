# m16f @3907 (2 Dec 2026), candidate, not the submission

One trained network, no wrapper. Copy student of m15 @3598 with a sprint rule teacher (rules act above ~5.6 m/s
estimated speed, straight running only):
- front-knee stride 14 % longer, rear-thigh stride 3 % longer, rear-knee stride 5 % shorter
  (the shorter rear knee stops the rear calf from touching its hip at top speed);
- front calf −0.05 rad, rear calf +0.01 rad (keeps the wheel gap and the nose level);
- at command 7 the network is shown 7.45 m/s, only once the robot is already fast.

Teacher labels on flat, straight, unloaded rows only; every other row is held to m15. 310 updates from m15, 4096
environments, copy weight 1000, learning rate 2e-5, training seed 43.

## Files
- `final.pt`: TorchScript policy (360 → 16), md5 700e2d557f43fa87c8a0fe3f6836a591
- `final_weights.pt`: training checkpoint `model_3907.pt`, md5 d18b5466c403ca30c4364c5026fc29e3
- `deploy.yaml`: same as m15 (lateral limit ±1.0; gains and actuator values unchanged)
- `agent.yaml`: training configuration of the run

## Measured against m15
Team evaluator, measured leg curve, flipped braking, sensor noise on, 36 seeds.

| | m15 @3598 | m16f @3907 |
|---|---|---|
| Peak, 0 / 10 / 20 ms delay | 6.65 / 6.72 / 6.45 m/s | 6.88 / 6.77 / 6.46 m/s |
| 100 m, 0 / 10 / 20 ms | 16.91 / 16.63 / 17.22 s | 16.49 / 16.54 / 17.14 s |
| Same-side wheel gap, 0 / 10 / 20 ms | 298 / 269 / 247 mm | 299 / 275 / 251 mm |
| Self-contacts in the dashes, 0–20 ms | none | none |
| Knees / thighs / wheels asked ≥ 95 % at top speed | 62.3 / 29.3 / 25.4 % | 63.3 / 33.4 / 33.7 % |
| Launch dip, sprint pitch | 3.8°, −2.5° | 3.8°, −2.5° |
| Obstacle group | 97 / 108, no fall | 98 / 108, 4 falls on 10 cm blocks |
| 10 kg payload group | 21 / 21 | 21 / 21 |
| Pushes + sim-to-real (3 seeds) | 79 / 102, no fall | 75 / 102, no fall |
| 100 m at 30 ms delay | 19.41 s | 19.62 s |

**The 27 push and sim-to-real failures:**
- 22 are side pushes at top speed that do not meet the battery's relative recovery tolerance (m15: 18).
- 5 are self-contacts at kp × 1.2 and 30 ms delay, as for m15.

**Wheels:** the wheels sit at their torque limit more often than m15's, mostly while spinning in the air. Wheel speed
above 40 rad/s is less frequent than m15's.

**Not measured on m16f:** combined velocity commands, slopes and the full command list, low friction, football pitch.
