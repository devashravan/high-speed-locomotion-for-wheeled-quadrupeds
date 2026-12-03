# 38: m22 @5342 analysis (3 Dec 2026)

## The question

The owner added m22 @5342 (MoE side). Its lineage is m17a → m18v (slopes) → m20b (front-calf smoothing) → m22 (drifting actuator delay on 35 % of envs).
- **Jit:** `final.pt`, md5 aad4858c….
- **deploy.yaml:** identical to m15's except vy ±0.5.

The owner asked for every scenario we have, covering the organisers' hidden sim evaluation and the sim-to-real gap.

## What was run

All runs use matched seeds, the flip law, the measured curve and training-level noise. Every battery was run on m22, m15 @3598 and r14d @89 together.
- **Gate:** 390 runs per model.
- **Multi-seed:** 225 runs.
- **Grass v2:** 120 runs.
- **Command sweep:** 84 runs.
- **New `eval_critic/run_sim2real.py`:** 190 runs per model (commits 5a45a02 to 44d1956). It covers:
  - delay jumps and drops mid-dash, and per-step jitter (new `--latency-jump`);
  - motor derating, kd ±30 %, sensor noise ×2 and ×3, encoder bias up to ±0.05;
  - a slippery patch and random μ;
  - a combined worst case;
  - a derated stop, and a derated 10 kg dash;
  - 250 N pushes on a leg;
  - a noisy 10 kg stand.
- **Local sim2sim `--analyze`:** at commands 7 and 6.5, plus combined commands.

Server output: `analysis/{gate,gate_ms,grass2,cmdsweep,sim2real}/m22_5342`.

## Results (m22 / m15 / r14d)

| | m22 | m15 | r14d |
|---|---|---|---|
| 100 m cmd 7, 0 / 15 / 20 / 30 ms | **16.54** / 16.80 / 17.41 / 19.15 | 16.90 / 16.87 / 17.28 / 19.12 | 16.86 / **16.36 / 16.43 / 16.65** |
| held speed at 0 ms | **6.77** | 6.56 | 6.44 |
| dash self-contact | only at 30 ms (4/6), plus kp 1.2 | only at 30 ms (4/6), plus kp 1.2 | none |
| mid-speed rms, 0 / 15 / 20 ms (multi-seed) | 0.19 / 0.39 / 0.44 | 0.14 / 0.30 / 0.37 | 0.10 / 0.06 / 0.04 |
| mid-command overshoot (cmd 5.5 at 15 / 20 ms) | +0.61 / +0.59 | +0.51 / +0.50 | −0.11 / −0.11 |
| obstacles, multi-seed | **23/36**, 0 falls | 21/36, 2 falls | 15/36, 1 fall |
| grass, wheel-contact runs of 96 | **4** | 18 | 45 |
| grass t100, dry firm / dry turf / dry long bumpy / wet long bumpy | 17.13 / 18.17 / 26.0 / 27.9 | 17.10 / 18.03 / 24.6 / 26.2 | 16.46 / 17.23 / **19.3 / 19.7** |
| 10 kg corner stops, falls, multi-seed (3 / 5 / 7 m/s) | 10/10, 10/10, 9/10 (pitch) | 10, 10, 10 | 4, 6, 10 (roll) |
| 10 kg corner turn at vx 4, wz ±1 | 7/20 fall | 6/20 | **0/20** |
| slopes | 20/21 | 19/21 (1 fall) | 20/21 |
| trunk pushes 250 N | 17/17 | 17/17 | 17/17 |
| lateral vy / reverse / wz at vx 6 + wz 0.6 | **0.96 / −0.74 / 0.50** | 0.97 / −0.74 / 0.52 | 0.49 / −0.45 / 0.30 |

### Sim-to-real battery (3 seeds per case, mean t100 in s)

| | m22 | m15 | r14d |
|---|---|---|---|
| delay jump 0 → 20 ms, 0.2 s: ww runs / falls | 6/12 / 0 | 2/12 / 0 | 5/12 / 0 |
| delay jump 0 → 30 ms, 0.2–0.5 s: ww / falls | 16/24 / 0 | 18/24 / 1 | 20/24 / 0 |
| delay drop 20 → 0 ms: ww | 1/12 | 0/12 | 8/12 |
| jitter U[0, 20] / U[10, 30] ms | 17.15 / 17.71 | 17.14 / 18.10 | 16.81 / 16.78 |
| torque ×0.85, 0 / 20 ms | 17.28 / 18.10 | 17.54 / 17.99 | 17.49 / **16.96** |
| torque ×0.7, 0 / 20 ms | 18.73 / 19.18 | 18.99 / 19.11 | 18.65 / **17.98** |
| kd ×0.7 at 20 ms | 20.27 (pitch 13°) | 20.15 | **16.71** |
| noise ×3, encoder bias ±0.05, μ patch, random μ | no falls, ≤ +0.8 s | same | same |
| combo at 20 ms (torque 0.85, kp 0.9, noise ×2, bias 0.03) | 18.43 | 18.48 | **17.61** |
| derated 10 kg rear-corner dash at 20 ms | 27.1 s, held 4.15 | 31.4 s | 26.5 s |
| 250 N on a calf or thigh, falls | 4/12 | 5/12 | 3/12 |
| 30 s stand, noise ×2, 10 kg corner: creep | 1.18 m | 1.18 m | 1.18 m |

Abbreviation: ww = same-side wheel–wheel contact.

### Hardware analytics (cmd 7, 20 s, 0 ms; m22 vs m15 vs r14d)

- **Rear calf on the torque-speed bound:** 51 % vs 52 % vs 46 % of the run.
- **Rear calf peak speed:** 22.7 rad/s, which is 187 % of the no-load speed (m15 183 %, r14d 178 %).
- **Rear calf hard stop:** passed by about 0.15 rad, in all three.
- **Flight phase:** 39 % vs 34 % vs 34 %. Landings reach 2.6 body weights.
- **Front thigh:** peaks at 97 % of its 40 N·m limit.
- **Mechanical CoT:** 0.78 vs 0.81 vs 0.80, at about 1.08 kW mean.

## Conclusions

**What m22 adds over m15:**
- **The fastest 0 ms dash we have:** 16.54 s, about 0.3 s faster than either other model.
- **Best contact margin:** 4 grass wheel-contact runs of 96.
- **Best obstacles:** 23/36 with no falls.
- **Fewer delay-drop contacts** than r14d.
- **Lateral, reverse and yaw authority** are kept from m15.
- **The README's delay-jump risk is real, but not unique to m22.** All three models touch wheels under 20–30 ms jumps, and none falls.

**What m22 does not fix:**
1. **Loaded corner stops.** It falls in 29 of 30, pitching over about 1 s after the stop. This is the same flaw as m15 and is the biggest hidden-sim risk.
2. **Constant delay.** At 15–20 ms it gives up 0.45–1.0 s per 100 m to r14d. More command does not help: at 20 ms, held speed is flat at about 6.25 m/s from cmd 6.25 upward. Mid commands overshoot by about 0.6 m/s.
3. **Delay sensitivity compounds the hardware mismatch.** Derating, low kd or the combo case all cost 1–3.5 s at 20 ms, against 0.1–1.2 s for r14d.
4. **Long or soft grass.** It is 6–8 s slower than r14d.
5. **Rear calf.** It runs beyond the no-load speed and into the hard stop, as the whole family does.
6. **Inputs never tested in training.** Leg pushes and the noisy loaded stand fail for all three models.

**Hidden sim vs hardware.** If the hidden sim runs near 0 ms, m22 is the best scorer apart from loaded stops and turns. If the hardware loop runs at 15–20 ms, r14d is faster and degrades far less. Measuring the hardware loop delay decides between them.

## Realistic corrections

These are the order of work from plan 37, still unlaunched. Each needs owner approval and a Codex round before any launch.
1. **Loaded-stop teacher on m22.** Use r14d-style hold rows on 10 kg corner stop and turn rows. Run an A/B at 3, 5 and 7 m/s and 0, 15 and 20 ms, reporting the fall rate plus peak pitch and stopping distance.
2. **Per-delay mid-speed rows (r5-style)**, to remove the 0.6 m/s overshoot and the 20 ms plateau. Do this only if the measured hardware delay is at least 10 ms.
3. **Field measurements:** loop delay, a coast-down on the turf, and the calf stop geometry and derating.
