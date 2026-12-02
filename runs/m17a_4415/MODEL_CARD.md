# m17a @4415 (2 Dec 2026), the submission

One trained network, no wrapper. Obstacle fine-tune of m16g @4106 (m16f + rear-calf fix).

**What was wrong with m16g on obstacles:** at command 7 it met the first sharp 10 cm edge while still speeding up in
the running gait (3-4.5 m/s), and the front wheel touched the rear wheel on the same side. Training never showed this
situation: on obstacle and rough tiles the commands were capped at 3.5-4 m/s, and top commands appeared on flat
tiles only.

**What the training changed:**
- Teacher: m16f + rear-calf rule + the quiet-ground rule (while the trunk shakes and the speed estimate is below
  4.4-5.0 m/s, the policy is shown a command of at most 3.0 m/s). Labels on every row.
- New share of training robots (35 % of eligible rows): unloaded robots on obstacle and rough tiles get a straight
  5.6-7 m/s command with the evaluator's line hold.
- 310 updates from m16g, 4096 environments, copy weight 1000, learning rate 2e-5, training seed 42.

## Files
- `final.pt`: TorchScript policy (360 -> 16), md5 b563f289d0f67760f1359ce5244b3d8b
- `final_weights.pt`: training checkpoint `model_4415.pt`, md5 6cc030f2a3898d02a997b2e8c41440ec
- `deploy.yaml`: same as m16f's package (forward -1 to 7, lateral +-1.0, yaw +-1.0; gains and actuator values
  unchanged)
- `agent.yaml`: training configuration of the run

## Measured against m16g
Team evaluator, measured leg curve, flipped braking, sensor noise on.

| | m16g @4106 | m17a @4415 |
|---|---|---|
| Peak, 0 / 10 / 20 ms delay (36 seeds) | 6.883 / 6.792 / 6.395 m/s | 6.896 / 6.797 / 6.370 m/s |
| 100 m at 0 ms | - | 16.57 s |
| Same-side wheel gap, worst seed, 0 / 10 / 20 ms | 300.0 / 266.2 / 254.5 mm | 300.3 / 272.4 / 245.9 mm |
| Obstacle group (6 courses x 3 terrains x 6 noise seeds) | 88 / 108, 3 falls | **102 / 108, no fall** |
| 10 kg payload group (3 seeds) | 21 / 21 | 21 / 21 |
| Pushes + sim-to-real (102 runs) | 74, no fall | 74, no fall |
| Sprint grounds without snow, 3 seeds | 72 / 72 clean | 71 / 72 (football ground, seed 1: self-contact) |
| Sprint grounds, mean peak / 100 m (3 seeds) | 6.37 m/s / 18.13 s | 6.21 m/s / 18.75 s |

**The 6 obstacle failures:** all self-contacts, no fall: 4 on the mixed course, 2 on 10 cm blocks. The launch into the
first obstacle no longer fails.

**Slower on rough soft grounds:** it has learned to slow down when the trunk shakes, so the rough grounds cost time:
farm field +2.97 s, long lawn +2.65 s, wood chips +1.95 s, mud +1.38 s, grass +0.80 s per 100 m. Flat, tartan, asphalt and
sports hall unchanged; football ground +0.19 s.

**Weak spots:** the 20 ms wheel gap is 1 mm under m15's 247 mm. In a 0.2-friction test (7 m/s straight, then turning at
1 rad/s) m17a and m16g each had a self-contact; m16f and m15 had none (one seed).

**Pushes and sim-to-real:** 74 of 102, no fall (m14: 96). 23 failures are side or back pushes at top speed that do not
recover within the evaluator's tolerance; 5 are self-contacts with the joint gains raised 20 % (kp x1.2, 3) or 30 ms delay (2).
