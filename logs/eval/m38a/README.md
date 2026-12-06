# Evaluation results of final.pt (m38a @7595)

Unless a file says otherwise, runs use xTerra's MuJoCo driver with the measured leg torque-speed curve, braking limited
by the same curve (`XT_LEG_BRAKE=mirror`), sensor noise on, and the organiser's actual wheel speed limit W (33-35 rad/s,
modelled as wheel joint damping, `XT_WHEEL_W`). These are the results behind `submission/MODEL_CARD.md`. They ran on a
cluster CPU node (up to 240 parallel jobs); results are not bit-identical across machines, so compare distributions.

| file | what |
|---|---|
| `zero5_m38asub.json` | gate battery, 12 seeds (0-11) per cell, W 35 / 34 / 33: 100 m dash at 0 / 20 ms, drifting delay, braking, 250 N push at top speed, turning, uneven 6 cm at 5 m/s, 10 cm blocks, 15 / 25 degree slopes, steady commands 2-6, uneven 2 / 4 / 6 / 8 cm and 5 cm blocks at command 7, 10 kg payload (centred, shifted forward / sideways, on 4 cm uneven). One record per run |
| `zero5_m38asubx.json` | 10 cm blocks and push, seeds 12-35, W 35 / 34 / 33 (with the battery: 36 seeds per W; 108 block and 108 push runs) |
| `z5_m38a_report.txt` | the two batteries as tables (`python eval/scenario/zero5.py report m38asub m38asubx`) |
| `zero5_ub_m38sub.json`, `zero5_ub_m38subx.json`, `z5_ub_m38_report.txt` | the same battery on the same machine for m38 @7296 (it reproduces `logs/eval/m38/`: 100 m at W 34 18.10 s here, 18.11 s there) |
| `motor_rules_7595.txt` | motor rule, physics rate (`eval/scenario/motor_rules.py`): share of the 100 m dash (command step to 100 m) each joint spends at >= 95 % of its signed torque limit, W 35 / 34 / 33, 0 ms, 3 seeds each, for m36b @6997, m38 @7296 and m38a @7595 (the m36b and m38 rows reproduce the published tables within 0.4 points) |
| `tracking_table/` | `scripts/eval_policy_dhav1w.py` (xTerra's, its own motor model), flat, 8 s per command, 2.5 s transient: the command table of the model card (`runs.csv`, `summary.csv`, `tracking.png`) |
| `vx_tracking_m38a.jsonl` | commands 2-7 m/s, 0 / 20 ms delay, W 35 / 34, 3 seeds, 20 s: peak, held (mean of the last 8 s), error and rms against the command |
| `hw2/qA_m38a.*`, `hw2/qD_m38a.*` | sim-to-real qualification on fresh seeds 10000-10059 (`eval/scenario/hw2_sweep.py`), identical to m38's `qA_m38` / `qD_m38`: command 7, W 34, 8 conditions x 4 tasks x 60 seeds; double miss during the push x 60 |
| `hw2/fr_*`, `rk_*`, `p1a_*`, `p1b_*`, `g3_*`, `g4_*` (`_m38a_7595`) | the remaining sim-to-real sweeps m38 shipped, same factors, tasks and seeds: delay drifting 6-30 / 10-40 ms, 5 % missed commands, friction 0.2, grip step (fresh seeds 10000-10035); loop rate 45 / 50 / 55 Hz, IMU tilt under acceleration, joint friction; IMU mount tilt and filter lag, stale frame, joystick ramp; yaw / sideways at speed and relaunch; grass friction and 10 kg payload; full reverse at cruise and the stick past the clip |
| `suite_1348/` | the team's hard-constraint suite, 1348 cases, 10 seeds (seed k adds 1000 k to every case's simulator seed): `totals_10seeds.txt` (m36b, m40, m38, m38a per seed), m38a's `summary.md` and `results.csv.gz` per seed |
| `sweep_76x30/` | another team branch's sweep (`scripts/eval_scenario_dhav1w.sh` of `vel-est-split-arch`, its own evaluator, wheel 40 rad/s): 76 distinct cases x 30 seeds; `comparison_m36b_m38_m38a.txt` and m38a's `summary.csv` per seed |
| `extra/` | leg peak torque x U[0.75, 1] with random mirror / plateau braking (20 cases); half gravity (20 cases, 1 and 10 seeds); a 0.5 m road between two 15 degree slopes with swerves, drifting delay, IMU vibration and 2 % packet loss (10 seeds). m36b / m38 / m38a on identical draws. The scripts are the run records; they call the team suite's tree |
| `ssd/` | Steer-Search-Distil round 2 (`docs/METHOD.md`, section 7): the 11 wrappers of m38 and their scores on the 1348 cases, seed 0 (`search_scores_1348_seed0.txt`, `search_runs.tsv`, `screen1.txt`, `grid1.txt`, `ssd_search.sh`, `ssd_score.py`); teacher f220 against m38a (`teacher_vs_m38a_seed0.txt`) |

**About the suite.** `suite_1348/` and `ssd/` come from the team's evaluation suite (v1.9.0: the scenario suite, a
teammate's m40 simulator cells, the Blade Runner and DUNE ladder / field checks and the rl_ownfast critic battery,
3303 cases, merged to 1482 by removing near-duplicate physical conditions, then to 1348 by removing conditions outside
the challenge: delay > 30 ms, payload > 10 kg, slope > 25 deg, obstacle > 10 cm, wheel W < 30 rad/s, non-grass
surfaces). The suite tree is not part of this repository; the shipped files are its outputs. The knee floor of stage 68
was chosen on seed 0 of this suite, so seeds 1-9, `sweep_76x30/`, the battery and the sim-to-real sweeps are the
checks it did not see.

**Re-run** (from the repository root; CPU):

```bash
mkdir -p /tmp/pkg_m38a && cp submission/final.pt submission/deploy.yaml /tmp/pkg_m38a/
python eval/scenario/zero5.py run m38a=/tmp/pkg_m38a 0-11 35,34,33
Z5_CELLS=blocks10,push python eval/scenario/zero5.py run m38ax=/tmp/pkg_m38a 12-35 35,34,33
python eval/scenario/zero5.py report m38a m38ax
python eval/scenario/motor_rules.py run m38a=/tmp/pkg_m38a
HW_PKG=/tmp/pkg_m38a HW_SEED0=10000 python eval/scenario/hw2_sweep.py qA 7.0 60 8 nominal,drift100,jump,miss2,kp1.2,tick2,kp1.2kd1.2,realsag dash,push,brake,un4 34
python eval/scenario/hw2_sweep.py report eval/scenario/hw2/qA.jsonl
```
