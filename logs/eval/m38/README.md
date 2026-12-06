# Evaluation results of final.pt (m38 @7296)

All runs use xTerra's MuJoCo driver with the measured leg torque-speed curve, braking limited by the same curve
(`XT_LEG_BRAKE=mirror`), sensor noise on, and the organiser's actual wheel speed limit W (33-35 rad/s, modelled as wheel
joint damping, `XT_WHEEL_W`). These are the results behind `submission/MODEL_CARD.md`.

| file | what |
|---|---|
| `zero5_m38sub.json` | gate battery, 12 seeds (0-11) per cell, W 35 / 34 / 33: 100 m dash at 0 / 20 ms, braking, 250 N push at top speed, turning, uneven ground, 10 cm blocks, 15 / 25 degree slopes, steady commands 2-6, drifting delay. One record per run: fall, self-contact, finish, time, peak, mean speed, worst same-side wheel gap, wheel use |
| `zero5_m38subx.json` | 10 cm blocks and push, seeds 12-35, W 35 / 34 / 33 |
| `z5_m38_report.txt` | the two batteries as tables (`python eval/scenario/zero5.py report m38sub`) |
| `motor_rules_7296.txt` | share of the 100 m dash (command step to 100 m) that each joint spends at >= 95 % of its torque limit, physics-rate logs, W 35 / 34 / 33, 0 ms, 3 seeds each; 100 m times and peaks of those dashes |
| `hw2/*.jsonl`, `hw2/*.out` | sim-to-real sweeps (`eval/scenario/hw2_sweep.py`), one JSON line per run; `.out` = the printed table. Labels: `qA_m38` / `qD_m38` = final qualification of m38 on fresh seeds 10000-10059; `qA_ff04` ... `qE_ff04`, `ff_*`, `fr_m36b_f0*`, `jf*` / `jt*` = the offset search of stage 67 (constant-offset wrappers of m36b; `ff04` = front thighs -0.04 rad, the chosen value); `d1A` / `d1B` = m36b on the development seeds; `m37a_*`, `m39_*`, `m40*` = runs not used (`CHANGES.md`, section 4); `rk_*` = joint friction / IMU acceleration tilt / loop rate; `p1a_*` / `p1b_*` = IMU mount and lag, stale frame, joystick cells; `g3_*` = 10 kg payload and grass friction; `g4_*` = full reverse at cruise and the stick past the clip; `fr_*` = delay drifting 6-30 ms, 5 % missed commands, wet grass, grip step |
| `zero5_sk_*.json` | the same battery on the training machine for m38, the m39 / m40 / m40k runs and the f04 / g04 teachers, W 34, seeds 0-11 |
| `laptop_zero5_qsL_*.json` | battery on a second machine, fresh seeds 11000-11029, W 34: m36b, the ff04 wrapper, m38, m40 @7100 |
| `vx_tracking_w35.jsonl` | m38 (and a teammate's speed fine-tune of m36b, `d1b`, for comparison) at commands -1 ... 7, 0 / 20 ms delay, W 35, 3 seeds, 20 s: peak, held (last 8 s), mean |

**Re-run** (from the repository root; CPU):

```bash
mkdir -p /tmp/pkg_m38 && cp checkpoints/67_m38/model_7296_jit.pt /tmp/pkg_m38/final.pt && cp submission/deploy.yaml /tmp/pkg_m38/
python eval/scenario/zero5.py run m38=/tmp/pkg_m38 0-11 35,34,33
python eval/scenario/zero5.py report m38
HW_PKG=/tmp/pkg_m38 HW_SEED0=10000 python eval/scenario/hw2_sweep.py qual 7.0 60 8 nominal,drift100,jump,miss2,kp1.2,tick2,kp1.2kd1.2,realsag dash,push,brake,un4 34
python eval/scenario/hw2_sweep.py report eval/scenario/hw2/qual.jsonl
```

The training-machine copies of the evaluator ran with 14-22 parallel jobs; results are not bit-identical across
machines, so compare distributions (failure counts over many seeds), not single runs.
