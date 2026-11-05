# RPCGait: energy-shaped high-speed gait (warm start from B)

**Question.** Can the robot go faster than the rolling limit
(40 rad/s × 0.086 m = **3.44 m/s**) by letting the legs push, the way gaits
emerge from an energy penalty in Fu et al. 2021, *Minimizing Energy Consumption
Leads to the Emergence of Gaits in Legged Robots* (CoRL)?

**Task:** `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-RPCGait-Phase1`
(`phase1_highspeed_env_cfg.py`, `dhav1w_rpc_gait_env_cfg`). Built on arm B
(RPCUniform), warm-started from B `model_2499`, 3000 iterations.

## From the paper: used / not used

| Paper | Here |
|---|---|
| PPO, MLP, speed command | same (our PPO cfg and 360→16 MLP, unchanged) |
| Energy term −τᵀq̇ (12 leg joints, α = 0.04) | `energy` = Σ\|τ·q̇\| over all 16 joints, weight −1.25e-3 per W (~13% of net reward at 3 m/s), ×0.5 above 3.2 m/s commanded |
| No gait prior (no clock, no contact schedule) | same; our gait-blocking penalties are relaxed **only above 3.2 m/s**: `wheel_air_dwell` ×0.1, `wheel_contact_cycles` ×0.1, `joint_pos_penalty` ×0.2 |
| Survival bonus 20 × v_target | `high_speed_alive` = max(0, \|cmd_x\| − 3.2), weight 0.5 |
| Linear speed term −20·\|v − v_target\| | already present: `directional_progress` pays up to 1.05·\|cmd\| (rate cap raised to 4.2) |
| Minimal reward set | **not used**: our full reward set stays (stability, base height, smoothness) for normal driving |
| RMA adaptation module | **not used** (architecture change; deploy format) |
| 15,000 iterations × 100k samples (1.5 B samples, ~24 h) | 3000 iterations × 36,864 (~110 M samples, ~2.5 h), from a policy that already drives at ~3.2 m/s |
| Legs only (A1) | wheeled: rolling is cheaper, so legs are only expected above ~3.44 m/s |

## Command distribution

Fixed (no learning; `mode="uniform"`, `init_weights="dash"`): **45%** of moving
segments are dashes, meaning \|vx\| 3.2–4.2 m/s, \|vy\| ≤ 0.2, any yaw, terrain
level ≤ 3. The other tasks share the remaining 55% uniformly, including all
terrain levels and lateral speeds. That makes 57% of segments \|vx\| ≥ 3.2 and an
expected \|vx\| of 2.8 m/s. Forward range 0–4.2 m/s (21 bins), reverse up to 1 m/s.

## What is unchanged

Observations, actions, network, PPO, DR, terminations, terrain, the shared fixes
(base height above terrain, penalty caps). `model_N.pt` keys and the `deploy.yaml`
key tree are the same as B's; only `twist_command.lin_vel_x` = [−1, 4.2].

## What to watch (TensorBoard)

`Curriculum/hs_monitor/*` is a snapshot of robots commanded above 3.2 m/s, EMA-smoothed:

| Tag | Meaning | Success looks like |
|---|---|---|
| `vx_achieved`, `vx_p90` | forward speed reached | rising past ~3.3, p90 > 3.44 |
| `wheel_air_frac` | fraction of wheels off the ground | clearly > 0 and steady (not spikes) |
| `diag_pair_air` | one diagonal pair airborne (trot signature) | > 0 and growing |
| `power_W`, `cot` | energy at high speed | rises when legs push (expected) |

Also `Episode_Reward/energy`, `Episode_Reward/high_speed_alive`,
`Episode_Termination/fell_over` (must not climb), `Policy/mean_std`.

**Decision points:** ~500 iterations for the first signs, **~1000 to decide**. If
`vx_p90` ≤ ~3.3 and `wheel_air_frac` ≈ 0 at 1000, the gait is not emerging. Then
try: a lower energy weight, a stronger survival bonus, a diagonal-pair contact reward,
or a from-scratch run.

## Commands

```bash
python -m pytest tests/attnwalk -q
python tests/attnwalk/integration_gait_smoke.py --donor $R/*_rpc2_RPCUniform/model_2499.pt --device cuda:0
```
Training and eval commands are in the session notes; eval with the flat speed
sweep at 3.0–4.2 m/s plus sim2sim with `--analyze` at 3.5 and 4.0 m/s.

## Status at iteration ~2440 / 3000 (run `gait_ws_B`)

**Training health: fine.** No crash or collapse.

- `fell_over` is steady at ~1.1–1.4 after the warm-start spike.
- Mean episode length is ~520–570.
- Value loss is ~0.16.

**Hypothesis: not working.**

TensorBoard, robots commanded above 3.2 m/s:

| iteration | 0 | 200 | 1000 | 2000 | 2442 |
|---|---|---|---|---|---|
| `vx_achieved` | 1.23 | 2.73 | 2.73 | 2.80 | 2.81 |
| `vx_p90` | 1.90 | 3.39 | 3.45 | 3.51 | 3.49 |
| `wheel_air_frac` | 0.58 | 0.31 | 0.34 | 0.37 | 0.40 |
| `diag_pair_air` | 0.07 | 0.11 | 0.12 | 0.14 | 0.14 |
| `power_W` | 517 | 396 | 398 | 423 | 422 |
| `Policy/mean_std` | 0.71 | 0.70 | 0.74 | 0.77 | 0.77 |

- `vx_p90` gained only +0.1 m/s from iteration 200 to 2442, while
  wheels-in-the-air and power both rose.
- `Policy/mean_std` keeps climbing: the policy is getting noisier, not converging.

MuJoCo check of `model_2400` (leaderboard script, `--vmax 4.2 --sweep-beyond`):

| | B `model_2499` | gait `model_2400` |
|---|---|---|
| speed at a 3.5 / 4.0 / 5.0 m/s command | 3.16 / 3.20 / — | 2.94 / 3.01 / 3.08 |
| dash top speed / 100 m | 3.22 / 31.9 s | 3.19 / 33.4 s |
| 10 kg dash | falls at 4.3 s | finishes, 32.6 s |
| at 4.0 m/s command: wheel speed, leg-joint std, base-z std | 38.4 rad/s, 0.001 rad, 0.1 mm | 32.1 rad/s, 0.192 rad, 40 mm |

So the legs do move at high commands, but the wheels slow down
(32 vs 38 rad/s). The net steady speed is ~0.2 m/s **lower** than B's.
The energy term makes full-speed wheel spin expensive, and the leg motion it
allows does not produce thrust.

Soumil's Phase 3 `model_7299` gets 3.77 m/s with the wheels at the same
~38 rad/s as B and the legs adding ~0.5 m/s. Training reports `vx_p90` 3.49,
but MuJoCo gives ~3.0; that sim-to-sim gap is worth checking too (mjlab
actuator vs. the deploy.yaml DC-motor model).

**Decision:** let the run finish (cheap) and evaluate `model_3000` the same way.
Do not expect it to beat B on speed, and do not submit it. One side benefit:
it now carries 10 kg through the dash.
