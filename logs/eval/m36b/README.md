# Evaluation results of final.pt (m36b @6997)

All runs use xTerra's MuJoCo driver with the measured leg torque-speed curve, braking limited by the same curve
(`XT_LEG_BRAKE=mirror`), sensor noise on, and the organiser's actual wheel speed limit W (33-35 rad/s, modelled as wheel
joint damping, `XT_WHEEL_W`). These are the results behind `submission/MODEL_CARD.md`.

| file | what |
|---|---|
| `zero5_m36b_6997.json` | gate battery, 12 seeds (0-11) per cell, W 35 / 34 / 33 (and 28 for the dash): 100 m dash at 0 / 20 ms, braking, 250 N push at top speed, turning, uneven 2-8 cm, blocks 5 / 10 cm, 15 / 25 degree slopes, 10 kg payload (centred, shifted, on 4 cm), steady commands 2-6. One record per run: fall, self-contact, finish, time, peak, mean speed, worst same-side wheel gap, wheel use |
| `zero5_x_m36b_6997.json` | blocks 10 cm and push, seeds 12-35, W 35 / 34 / 33 (with the battery: 36 seeds per W; 108 block runs in total) |
| `motor_rules_6997.txt` | share of the 100 m dash (command step to 100 m) that each joint spends at >= 95 % of its torque limit, physics-rate logs, W 35 / 34 / 33, 0 ms, 3 seeds each |

**Re-run the battery** (from the repository root; CPU, 2 jobs by default, `Z5_JOBS` to change):

```bash
mkdir -p /tmp/pkg_m36b && cp checkpoints/66_m36b/model_6997_jit.pt /tmp/pkg_m36b/final.pt && cp submission/deploy.yaml /tmp/pkg_m36b/
python eval/scenario/zero5.py run m36b=/tmp/pkg_m36b 0-11 35,34,33    # writes eval/scenario/zero5_m36b.json
python eval/scenario/zero5.py report m36b
```

`Z5_CELLS=dash0,push` (comma list) limits the cells. The 100 m dash cell is
`eval/scenario/eval_obj4.py --cmd-vel 7 0 0 --distance 100 --heading-hold line --leg-curve measured --obs-noise 1`.
`eval_obj4.py` is `eval_scenario_dhav1w.py` plus the wheel limit (`XT_WHEEL_W`) and the delay options used in
objectives 4-5 (drifting delay `--latency-ms 0 20` with `XT_LAT_TAU_MS`, stale sensors).
