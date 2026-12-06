# Evaluation: the scenario evaluator and its cases

The robustness numbers of the m17a and m14 submissions (`logs/eval/m17a/`, `logs/eval/m14/`) come from
`eval/scenario/eval_scenario_dhav1w.py`:
dashes, pushes, obstacles, payload, friction, slopes, delay and the football pitch. The tracking table and CoT come from
xTerra's `scripts/eval_policy_dhav1w.py`.

- **What the evaluator is:** a scenario runner built on xTerra's MuJoCo driver (`eval/scenario/sim2sim_mujoco_dhav1w.py`
  and its helpers, kept as their own copies in `eval/scenario/` so they never mix with `scripts/`).
- **Each run:** one policy, one scenario. It writes `metrics.json` (peak / held speed, 100 m time, fall, self-contact,
  push recovery, posture) and a time series.
- **This copy:** gives the same numbers as the copy that produced the results. Same `submission/final.pt` dash, every metric equal.

## Motor law and settings used for every number

```bash
export XT_LEG_BRAKE=mirror          # leg braking limited by the motoring curve (the organiser's rule)
ARGS="--policy submission/final.pt --deploy-cfg submission/deploy.yaml --leg-curve measured --obs-noise 1"
```

- `--leg-curve measured`: the measured leg torque-speed curve.
- `--obs-noise 1`: sensor noise on.
- `--noise-seed N`: the noise sample. Our screens use 36 seeds per case, 0–35.
- `--seed N`: terrain layout and push times.
- Run from the repository root with `PYTHONPATH=.`.

## Single scenarios (examples)

```bash
P="python eval/scenario/eval_scenario_dhav1w.py $ARGS --no-plot"
$P --cmd-vel max 0 0 --distance 100 --heading-hold line --noise-seed 0                 # 100 m dash at the top command (7 m/s)
$P --cmd-vel max 0 0 --distance 100 --heading-hold line --latency-ms 20                # the same with 20 ms action delay
$P --cmd-vel max 0 0 --distance 100 --heading-hold line --push-force 250 --push-dur 0.1 --push-side left   # side push at top speed
$P --cmd-vel max 0 0 --distance 100 --heading-hold line --payload-kg 10 --com-shift 0.07 0.07 0.14        # 10 kg, robot COM shifted
$P --cmd-vel max 0 0 --distance 100 --heading-hold line --terrain blocks --terrain-height 0.10            # 10 cm blocks
$P --cmd-vel 6.5 0 0 --distance 100 --heading-hold line --terrain football --terrain-height 0.020 --friction 0.5   # football pitch
$P --cmd-vel 3 0 0.5 --duration 10                                                       # any (vx, vy, wz) command
XT_SLOPE_TILT=15 $P --cmd-vel max 0 0 --duration 10                                      # 15 degree slope (gravity tilted)
```

Add `--viewer` to watch a run.

## The battery: `eval/scenario/eval_scenario_dhav1w.sh`

```bash
XT_LEG_BRAKE=mirror PY=python bash eval/scenario/eval_scenario_dhav1w.sh submission/final.pt --groups A,B,C,D,E,F,G,H
```

It reads the command limits from the `deploy.yaml` next to the policy (`submission/deploy.yaml`): "max" is the top forward command, 7 m/s. Cases are pass / fail; a run
fails on a fall, a self-contact, leaving the track or missing the case's target. A summary table goes to the output
folder.

| group | cases |
|---|---|
| **A. dash** | `dash_flat` (100 m at max), `dash_uneven` (6 cm bumps) |
| **B. control** | `drift_no_hold`, `spin_left`, `spin_right`, `turn_left`, `turn_right`, `backward`, `lateral`, `stop_from_max`, `random_cmds` |
| **C. payload** | 10 / 15 / 20 / 25 kg, each with whole-robot COM shift none / x ±7 cm / y ±7 cm / z +14 cm / corner (7, 7, 14 cm), dash at max. Our payload group = the 10 kg cases (7) |
| **D. pushes** (250 N, 0.1 s) | `stand_left/right`, `half_left/right` (half speed), `max_left/right/back` (top speed), `turn_left_out/right_out`, `brake_front` (push while braking from top speed), `max_three` (three alternating pushes) |
| **E. terrain** at max | `uneven_4cm`, `uneven_8cm`, `bars_10cm`, `blocks_10cm`, `step_10cm`, `mixed` |
| **F. friction** | `mu_0.3`, `mu_0.5`, `mu_1.2`, `patches` (random 0.2–1.0), `split_left_ice` / `split_right_ice` (one side 0.2), `drop_and_brake`, `turn_mu_0.3` |
| **G. sim-to-real** at max | `latency_10/20/30ms`, `noise_bias` (noise + encoder bias), `kp_0.8`, `kp_1.2`, `kd_0.8`, `kd_1.2`, `torque_0.8` |
| **H. stacked** | 10 kg corner payload + three alternating pushes + random friction 0.3–1.0 + 20 ms delay + sensor noise and encoder bias, on flat / uneven 6 cm / bars 10 cm |

**Push recovery rule:** recovered = the planar speed error is back inside max(0.2, 1.5 × its mean in the second before
the push), for 0.5 s, within 4 s.

## The battery under the wheel limit: `eval/scenario/zero5.py`

The battery numbers of the current submission (`submission/MODEL_CARD.md`, `logs/eval/m38a/`; the previous submissions
in `logs/eval/m38/` and `logs/eval/m36b/`) come from `eval/scenario/zero5.py`,
which runs `eval/scenario/eval_obj4.py` once per (W, cell, seed). `eval_obj4.py` is `eval_scenario_dhav1w.py` plus
the organiser's actual wheel speed limit W (`XT_WHEEL_W`, as wheel joint damping) and the delay options of the
sim-to-real work (`--latency-ms lo hi` with `XT_LAT_TAU_MS` for a delay that drifts within a run; stale sensors).
`zero5.py` always sets `XT_LEG_BRAKE=mirror`, the measured leg curve and sensor noise; cells and seeds are listed at the
top of the file.

```bash
Z5_JOBS=8 python eval/scenario/zero5.py run m38a=$PWD/submission 0-11 35,34,33   # all default cells, seeds 0-11, W 35 / 34 / 33
Z5_CELLS=blocks10,push python eval/scenario/zero5.py run m38ax=$PWD/submission 12-35 35,34,33
python eval/scenario/zero5.py report m38a m38ax
```

m38a's battery also ran the payload and terrain-severity cells (`Z5_CELLS=...,un2c7,un4c7,un6c7,un8c7,blk5c7,pl10,pl10f,pl10s,pl10u4`).

## The motor rule: `eval/scenario/motor_rules.py`

The team's motor rule: every joint at >= 95 % of its signed torque limit for < 35 % of the 100 m dash (command step
to 100 m), wheels above 35 rad/s as rarely as possible. With `XT_EVAL_DUTY=1`, `eval_obj4.py` counts per physics step
the applied torque at >= 95 % of the limit at that speed (`a95`) and the requested torque at >= 95 % (`c95`, reads
higher); `motor_rules.py` runs the dashes (W 35 / 34 / 33, seeds 1-3, 0 ms) and prints the worst joint of each type.
It reproduces the published m36b and m38 tables (`logs/eval/m36b/motor_rules_6997.txt`, `logs/eval/m38/motor_rules_7296.txt`,
made with a laptop script that was not kept) within 0.4 points.

```bash
python eval/scenario/motor_rules.py run m38a=$PWD/submission   # 9 dashes, then the table
```

## The sim-to-real sweep: `eval/scenario/hw2_sweep.py`

Stage 67 (m38) was chosen and checked with this sweep (results: `logs/eval/m38/hw2/`, one JSON line per run); stage 68
(m38a) was qualified with it (`logs/eval/m38a/hw2/`). It runs
`eval_obj4.py` at a command (7.0 for the submission) on four tasks: `dash` (100 m from standing), `push` (the dash
with a 250 N, 0.1 s side push at 9 s), `brake` (command released at 8 s; pass = a real stop: planar speed < 0.25 m/s
through the last 0.5 s, no reversal) and `un4` (100 m on 4 cm uneven ground); a run fails on a fall, a self-contact
or an unfinished task. Factors (each a set of evaluator switches, all off by default):

| group | factors |
|---|---|
| delay | `lat6`, `fix20/30`, `drift100` (0-20 ms, drifting, 100 ms hold), `drift630`, `jump` (6 -> 20 ms for 0.2 s at a seed-dependent stride phase) |
| missed commands | `tick2` / `tick5` (2 / 5 % at 6 ms), `miss1` / `miss2` (one / two scripted misses at cruise), `miss2push`, `miss2brk` |
| motors | `kp1.05` ... `kp1.2`, `kp1.2kd1.2`, `osf05` / `osf1` (braking above no-load speed), `realsag` / `weakbatt` (battery), `jfric02` / `jfric05` (joint friction) |
| sensors | `imu_p2` / `imu_pm2` / `imu_r2` (mount tilt), `imu_lp10` / `imu_lp20` (filter lag), `imu_mix`, `imuacc_p` / `imuacc_m` (tilt under acceleration), `obslag20` (stale frame), `hz45` / `hz55` (loop rate) |
| ground / load | `mu05`, `mu035`, `mu02`, `mustep`, `pay10` |
| operator cells | `yawhi`, `lathi`, `relaunch`, `rev` (full reverse at cruise), `over10` (stick past the clip) |

```bash
HW_PKG=$PWD/submission HW_SEED0=10000 python eval/scenario/hw2_sweep.py qual 7.0 60 8 nominal,drift100,jump,miss2,kp1.2,tick2,kp1.2kd1.2,realsag dash,push,brake,un4 34
python eval/scenario/hw2_sweep.py report eval/scenario/hw2/qual.jsonl
```

`HW_SEED0=10000` gives the fresh seeds of the final qualification (seeds below 10000 were used while choosing).

## How the results in `logs/eval/` were produced

| result | scenarios |
|---|---|
| `dash_100m/` | 100 m dash at max, noise seeds 0–35, at 0 / 10 / 20 / 30 ms delay; peak, held speed, time, closest same-side wheel distance, launch dip, pitch, motor-limit use |
| `obstacles_pushes_payload/` | battery groups E (obstacles), D + G (pushes, sim-to-real) and C (payload), noise seeds 0–5 / 0–2 / 0–2 |
| `commands_slopes_payload/` | every command of the declared range for 10 s on flat, 15 and 25 degree slopes (`XT_SLOPE_TILT`) and with 10 kg; combined commands and command switches |
| `friction/` | stand, walk, dash and turn at wheel friction 0.2 / 0.4 / 0.8 / 1.0 |
| `football_pitch/` | 100 m at 6.5 m/s on `--terrain football`, grades 10 / 20 / 35 mm, friction 0.8 / 0.5 / 0.35 / 0.2, 2 layouts |
| `tracking_table/` | `scripts/eval_policy_dhav1w.py` (xTerra's), 8 s per command |
