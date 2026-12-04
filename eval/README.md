# Evaluation: the scenario evaluator and its cases

The robustness numbers of the m17a and m14 submissions (`logs/eval/m17a/`, `logs/eval/m14/`) come from
`eval/scenario/eval_scenario_dhav1w.py`:
dashes, pushes, obstacles, payload, friction, slopes, delay and the football pitch. The tracking table and CoT come from
xTerra's `scripts/eval_policy_dhav1w.py`.

- **What the evaluator is:** a scenario runner built on xTerra's MuJoCo driver (`eval/scenario/sim2sim_mujoco_dhav1w.py`
  and its helpers, kept as their own copies in `eval/scenario/` so they never mix with `scripts/`).
- **Each run:** one policy, one scenario. It writes `metrics.json` (peak / held speed, 100 m time, fall, self-contact,
  push recovery, posture) and a time series.
- **This copy:** gives the same numbers as the copy that produced the results. Same `final.pt` dash, every metric equal.

## Motor law and settings used for every number

```bash
export XT_LEG_BRAKE=mirror          # leg braking limited by the motoring curve (the organiser's rule)
ARGS="--policy final.pt --deploy-cfg deploy.yaml --leg-curve measured --obs-noise 1"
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
XT_LEG_BRAKE=mirror PY=python bash eval/scenario/eval_scenario_dhav1w.sh final.pt --groups A,B,C,D,E,F,G,H
```

It reads the command limits from `deploy.yaml`: "max" is the top forward command, 7 m/s. Cases are pass / fail; a run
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

## The m36b battery under the wheel limit: `eval/scenario/zero5.py`

The numbers of the current submission (`submission/MODEL_CARD.md`, `logs/eval/m36b/`) come from `eval/scenario/zero5.py`,
which runs `eval/scenario/eval_obj4.py` once per (W, cell, seed). `eval_obj4.py` is `eval_scenario_dhav1w.py` plus
the organiser's actual wheel speed limit W (`XT_WHEEL_W`, as wheel joint damping) and the delay options of the
sim-to-real work (`--latency-ms lo hi` with `XT_LAT_TAU_MS` for a delay that drifts within a run; stale sensors).
`zero5.py` always sets `XT_LEG_BRAKE=mirror`, the measured leg curve and sensor noise; cells and seeds are listed at the
top of the file.

```bash
mkdir -p /tmp/pkg && cp final.pt deploy.yaml /tmp/pkg/
Z5_JOBS=8 python eval/scenario/zero5.py run m36b=/tmp/pkg 0-11 35,34,33   # all default cells, seeds 0-11, W 35 / 34 / 33
Z5_CELLS=blocks10,push python eval/scenario/zero5.py run m36b=/tmp/pkg 12-35 35,34,33
python eval/scenario/zero5.py report m36b
```

## How the results in `logs/eval/` were produced

| result | scenarios |
|---|---|
| `dash_100m/` | 100 m dash at max, noise seeds 0–35, at 0 / 10 / 20 / 30 ms delay; peak, held speed, time, closest same-side wheel distance, launch dip, pitch, motor-limit use |
| `obstacles_pushes_payload/` | battery groups E (obstacles), D + G (pushes, sim-to-real) and C (payload), noise seeds 0–5 / 0–2 / 0–2 |
| `commands_slopes_payload/` | every command of the declared range for 10 s on flat, 15 and 25 degree slopes (`XT_SLOPE_TILT`) and with 10 kg; combined commands and command switches |
| `friction/` | stand, walk, dash and turn at wheel friction 0.2 / 0.4 / 0.8 / 1.0 |
| `football_pitch/` | 100 m at 6.5 m/s on `--terrain football`, grades 10 / 20 / 35 mm, friction 0.8 / 0.5 / 0.35 / 0.2, 2 layouts |
| `tracking_table/` | `scripts/eval_policy_dhav1w.py` (xTerra's), 8 s per command |
