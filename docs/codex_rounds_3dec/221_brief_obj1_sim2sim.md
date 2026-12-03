# 221 — Objective 1 (sim-to-sim agreement): agree the BASELINE measurement only

Answer in `221_codex_reply.md`. Planning only, no code, no launches, and no fix methods (the team lead decides those
after seeing the baseline). Claude proposes below; attack it, add what is missing, cut what is not needed.

## The question
Which numbers can we trust? Same checkpoint, same scenario, in (a) the training simulator, (b) our team evaluator,
(c) xTerra's evaluation (only reported numbers; their updated code is not in our hands as far as we know).

## Inventory so far (m17a @4415 configs; please check and extend)

| | Training (mjlab, MuJoCo-Warp, GPU) | Our evaluator (MuJoCo CPU, `rith-eval-local` / Mars `rith`) |
|---|---|---|
| Physics step | 0.005 s, implicitfast, impratio 10, Newton 10 iterations, elliptic cone | 0.0005 s, RK4, impratio 100, elliptic cone (from `dhav1w.xml`) |
| Control | 50 Hz (decimation 4) | 50 Hz (decimation 40) |
| Wheel contact | condim 6, friction 0.8 / 0.02 / 0.01, solimp width 0.001 (same as the evaluator since the 7 Nov fix) | same, from the MJCF |
| Leg motor law | measured curve (`_m2_leg_law`, measured_frac 1.0, offset 3 N m, brake range 0.7-1.0, derate), flipped braking on 75 % of envs | measured curve with `--leg-curve measured`; braking flipped with `XT_LEG_BRAKE=mirror` |
| Latency | 0-7 physics steps (0-35 ms), held per episode | fixed per case (0 / 10 / 20 / 30 ms) |
| Sensor noise | training noise ranges | deploy.yaml noise x 1 |
| Terrain | heightfield tiles (flat, rough, obstacles, a15) | built tracks (flat, uneven, bars, blocks, step, slope by gravity tilt) |

xTerra's reported numbers exist only for our s3d @2270 (30 Nov): flat command peaks 1..7 = 0.9 / 1.9 / 2.8 / 3.5 /
4.8 / 5.85 / 6.03; reverse -1 -> -0.36 flat, -0.20 15 deg, -0.03 25 deg; lateral 0.5 -> 0.06 flat, 0 slopes; vx 7 ->
3.53 (15 deg) / 0.80 (25 deg); payload 6 / 7 -> 5.19 / 5.54; clearances 0.044-0.063 m; 0 falls / self-contact.
Our evaluator on s3d (same commands, 10 s): flat 7 -> 6.03?, 15 deg 3.41, 25 deg 0.93 (others to be measured).

## Claude's proposed baseline (to attack)
1. **Evaluator vs xTerra (s3d):** run xTerra's command list on s3d in our evaluator (flat 1..7, -1, +-0.5 lateral, yaw
   +-1, slopes 15 / 25 at 7 and -1, payload 6 / 7 with COM +5 / +5 / +10 cm), 3 seeds, peak per command exactly as
   they report it; table ours vs theirs per row. Also with the linear leg law to see which law they likely used.
2. **Training sim vs evaluator (m17a and s3d):** the same flat command list and a 100 m dash in mjlab (play / eval
   mode, terrain flat, noise as deploy, latency fixed 0 / 20 ms) vs the evaluator; per command: peak, sustained, CoT,
   clearance, contact counts; plus a physics-step test: evaluator at 0.005 s / implicitfast vs 0.0005 s / RK4 on the
   same runs (isolates step size and integrator from everything else).
3. **Output:** one gap table per quantity (training sim minus evaluator, evaluator minus xTerra), with seed spread,
   and the list of quantities whose gap exceeds the seed spread.

Questions: (1) is this the right baseline (anything missing: latency model, actuator details, contact parameters,
mass / inertia, initial state, observation construction)? (2) which rows are most informative per hour of compute?
(3) what should the "done" gate of objective 1 be, stated as numbers we can measure?
