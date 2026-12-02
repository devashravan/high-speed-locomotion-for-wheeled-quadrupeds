# m16g @4106 (2 Dec 2026), parent of the submission m17a

One trained network, no wrapper. Copy student of m16f @3907 (200 iterations) with a teacher that keeps the rear calf
off its hip at top speed: m16f plus sprint-gated calf offsets, rear calf +0.03 rad and front calf -0.02 rad
(`rc3f2`). Teacher labels on flat, straight, unloaded rows only; every other row is held to m16f.

## Files
- `final.pt`: TorchScript policy (360 -> 16), md5 7f2ed9c24f27fef8823ad5e5c49ebaea
- `final_weights.pt`: training checkpoint `model_4106.pt`, md5 de66a7faf6def84c84a945fcd55eb317
- `deploy.yaml`: same as m16f's package (gains and actuator values unchanged)
- `agent.yaml`: training configuration of the run

## Measured
Team evaluator, measured leg curve, flipped braking, sensor noise on.

| | m16f @3907 | m16g @4106 |
|---|---|---|
| Peak, 0 / 10 / 20 ms (36 seeds) | 6.884 / 6.770 / 6.462 m/s | 6.883 / 6.792 / 6.395 m/s |
| Same-side wheel gap, worst seed, 0 / 10 / 20 ms | 299 / 275 / 251 mm | 300.0 / 266.2 / 254.5 mm |
| Sprint grounds without snow, 3 seeds | rear calf touches its hip on some grounds | 72 / 72 clean |
| Obstacle group (108 runs) | 98, 4 falls | 88, 3 falls |
| Payload group | 21 / 21 | 21 / 21 |
| Pushes + sim-to-real (102 runs) | 75, no fall | 74, no fall |

The obstacle loss (first sharp edge entered while still speeding up) is what m17a fixes.
