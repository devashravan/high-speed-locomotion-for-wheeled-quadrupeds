# Changes: p8_4400_mirror → p13_3500

3500 iterations of Phase 13 (`xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase13`) warm-started from
`runs/p8_4400_mirror/model_4400_mirror.pt`. Same actor architecture, inputs, actions and deploy contract;
the gait clock now runs to 5.2 Hz (Phase 8: 4.0 Hz). Design notes: `docs/phase13.md` (kept local).

## What changed in training

| # | Change | Why |
|---|---|---|
| 1 | **Terrain = what is scored:** 8 types up to 10 cm, flat 0.55 (rough 0.12, obstacles 0.07, steps 0.07, ridges 0.06, rubble 0.06, washboard 0.04, waves 0.03). No slopes, stairs or perlin hills (Phase 8: 13 types). | The sweep tests uneven 4–8 cm and 10 cm bars / blocks / step; hard unscored terrain held speed down. |
| 2 | **Evaluator wheels:** condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001, rolling 0.005–0.015 randomized. | Phase 8 trained without rolling resistance and read ~1 m/s too fast. |
| 3 | **Loose speed exam:** raise below a 10 % fall chance per 15 s run, lower above 20 % / 35 %. | The strict exam kept limits at the floor; safety is checked by the sweep instead. |
| 4 | **Leg drive:** signed `stance_stroke` (+1.5), sprint reward ×2 on easy terrain, swing protraction 0.75. | Speed has to come from the leg stroke once wheels have rolling drag. |
| 5 | **Thresholds:** torque above 90 % of the motor bound (−1), joint speed above 85 % of no-load (−1), joint limits ×3, flight phase (−0.5), self-collision −5 + termination, termination −200. | Push the legs inside the motors and joints; no flight phases. |
| 6 | **CaT** capped at 0.05 (was 0.5). | Larger CaT made policies stall at 2–3.5 m/s. |
| 7 | **Action noise inside its caps** (legs 0.5, wheels 0.4); LR 1e-4, entropy 0.002. | p8m's wheel std (0.85–1.03) sat above the cap, where the clamp passes no gradient. |

## Effect (scenario sweep, 114 runs)

| | p8_4400_mirror | p13_3500 |
|---|---|---|
| Runs passed | 98 | **102** |
| Flat 100 m dash | 3.16 m/s @ 9.0 stick, 4.76 @ 6.0 | **5.80 m/s (18.3 s)** |
| Uneven 4 / 8 cm | 4.38 / 3.94 (@ 6.0) | **5.26 / 4.71** |
| Bars / blocks 10 cm passed | 0 / 3, 0 / 3 (@ 9.0) | **3 / 3, 2 / 3** |
| Step 10 cm passed | 3 / 3 | 0 / 3 |
| Self-collision runs | 3 | 6 |

## Seen in the run (not fixed in this checkpoint)

- Speed limits stopped rising at iteration ~2500 (flat 7.0) while the measured flat speed stayed ~5.5 m/s.
- Action noise rose instead of falling (wheels back at the 0.4 cap, entropy 4.4 → 8.8): entropy 0.002 is too
  high for a warm start.
- Self-collision terminations grew after iteration 4500, so later checkpoints sweep worse.
