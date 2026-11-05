# Leaderboard-style evaluation (`scripts/leaderboard_eval_dhav1w.py`)

xTerra's sim evaluation is hidden ("expect it to be more rigorous"). The public
scoreboard shows **the velocity each team achieves and whether stability is
met**. This script is our stand-in for both. It measures every item the problem
statement judges, in MuJoCo, through xTerra's own policy loader, observation
builder, actuator torque–speed model and `deploy.yaml` contract
(`eval_policy_dhav1w.build_runtime` / `sim2sim_mujoco_dhav1w`). Nothing of
theirs is edited.

```bash
python scripts/leaderboard_eval_dhav1w.py --submission submission/            # what they would load
python scripts/leaderboard_eval_dhav1w.py --policy logs/.../model_2499.pt     # any training checkpoint
python scripts/leaderboard_eval_dhav1w.py --policy umang/model_1800_jit.pt    # TorchScript (e.g. VPIES) also works
python scripts/leaderboard_eval_dhav1w.py --policy ... --quick --mc 4         # ~1/3 of the rollouts
python scripts/leaderboard_eval_dhav1w.py --policy ... --only dash push       # selected scenarios
python scripts/leaderboard_eval_dhav1w.py --policy ... --vmax 4.0 --only dash100 sweep   # speed above the deploy.yaml cap
```

| Flag | Default | Meaning |
|---|---|---|
| `--cot abs\|pos` | `abs` | CoT used in the score (both are always reported) |
| `--min-progress` | `0.7` | terrain gate: fraction of the commanded distance that must be covered |
| `--start-method spawn\|fork\|forkserver` | `spawn` | worker start method for `--workers > 1`; `spawn` works on Windows and Linux |
| `--vmax` | deploy.yaml `lin_vel_x` max | RC full-throttle speed for the dash / sweep |
| `--weights` | see below | JSON dict overriding the component weights |

Outputs go to `analysis/leaderboard/<label>/`: `scorecard.md`, `results.json`,
`scenarios.csv`, `dash.png`, `yaw_speed.png` (all UTF-8). A one-line
leaderboard entry is printed at the end:

`<label> | top speed 3.22 m/s | 100 m 31.9 s | stability PASS/FAIL (n/m) | sim score x/100`

## What it runs and why

| Group | Scenarios | Problem-statement item |
|---|---|---|
| Speed | `dash100`: 100 m from a standing pose; RC throttle to the `deploy.yaml` forward limit over 0.5 s; a calm "driver" keeps the line with yaw only (aims 2 s ahead, ≤ 0.6 rad/s). `dash100_pl10`: the same with 10 kg at +14 cm. `sweep_vx_*`: constant commands, giving the max trackable speed | main criterion; real run = RC-driven 100 m dash from standing; ≥ 10 kg payload |
| Stability gate | `stand` (posture vs `default_joint_pos`, drift); `payload_com_*` (10 kg, COM ±7 cm x/y, +14 cm z, at 0.8 × v_max); `push_*` (250 N × 0.1 s lateral, both sides, standing / mid / high speed); `friction_*` (μ 0.4, 0.6, 1.2); `terrain_*` (10 cm uneven at 1 and 2 m/s; 6 full-width 5–10 cm curbs at x = 3, 6, … 18 m, 1 m/s for 24 s; 90 scattered 6–10 cm blocks in \|y\| ≤ 3 m, 1.5 m/s for 20 s with heading hold); `yaw_speed_*` and `slalom` at high speed; the two dashes | no falls, minor disturbances, payload envelope, unknown friction, ~10 cm obstacles, yaw comfortably at speed |
| Tracking | `track_*`: lateral ±0.5 / ±1.0, yaw ±0.5 / ±1.0 (±1.5 if trained), combined. Clamped to the `deploy.yaml` limits and de-duplicated (with `lin_vel_y` max 0.5 the 0.5 and 1.0 rows are one command) | low-speed lateral and yaw tracking |
| Robustness | `mc_*`: random friction, payload 0–12 kg, COM, ±10% motor strength, push, command | sim-to-real transferability |
| Audit (every rollout) | self-collision contacts and clearance, leg torque saturation, joint-limit margin, action power above 10 Hz, policy size (all actor parameters, MLP or TorchScript; other saved nets such as an estimator listed separately) and inference time; obstacle contacts on the curb / block courses | no self-collisions; hardware safety; Raspberry Pi compute |

**Fall:** \|roll\| ≥ 70° or \|pitch\| ≥ 70° (the hardware cutoff in the problem
statement), or the trunk touching the ground. A fall ends that rollout. Total
tilt is logged but is not the rule (it is ≥ max(\|roll\|, \|pitch\|)).

**A gate scenario fails** if the robot:

- falls (including during the 1 s zero-command settle);
- does not finish a dash (stalls: < 1 m of progress in 10 s);
- covers < `--min-progress` (0.7) of a terrain run's commanded distance;
- stops before the last curb (base 0.4 m past it).

**Stability met:** every gate scenario passes and no rollout self-collides.
The scorecard gives the reason for each failure. A warning is printed if the
robot never touched an obstacle on the curb or block course (the course was
not really tested).

**CoT:** the PDF asks for a low CoT but gives no formula, so both are reported:

- `cot_energy` (abs) = ∫ Σ\|τ·q̇\| dt / (m·g·d): braking counted as spent
  energy (conservative; the motors don't recover it). **Used in the score by default.**
- `cot_energy_pos` (pos) = ∫ Σ max(0, τ·q̇) dt / (m·g·d): positive work
  only, as Phase 3's `mechanical_cot` reward. `--cot pos` scores with this.
- P / (m·g·v) versions: `cot_power`, `cot_power_pos`.

On a straight dash the two differ by < 1% (B: 0.449 vs 0.448); they differ
more on curbs and with payload.

**`sim_score`:** our own weighting, NOT xTerra's: speed 40, CoT 10, tracking 15,
yaw at speed 15, disturbance 10, hardware 10. It is set to 0 when stability is not
met, following the README: "a great top speed with one fall scores zero". Override
with `--weights '{"speed": 50}'`.

**Trap A check:** the dash commands the `deploy.yaml` `twist_command.lin_vel_x`
maximum, as an evaluator that clamps RC input to it would. The script warns when
that limit is below what the policy can track, or below 2 m/s.

## v2 changes (fixes to v1)

| v1 problem | v2 fix |
|---|---|
| A dash DNF or a robot parked against a curb passed the gate | DNF, < 70% progress and an uncleared curb are gate failures, with the reason in the scorecard |
| CoT used \|τq̇\| only; the doc wrongly called it the problem statement's formula | both definitions reported; `--cot` picks the scored one |
| `lin_vel_y` / `ang_vel_z` max 0.5 created duplicate tracking (and yaw-at-speed) scenarios with the same name | commands clamped to the limits and de-duplicated |
| Curbs at x = 4…24 m, but 1 m/s × 20 s only reaches 20 m | curbs at x = 3…18 m, 24 s |
| Blocks run was open-loop and could drift out of the \|y\| ≤ 2 m corridor | heading-hold driver, corridor \|y\| ≤ 3 m, obstacle-contact count |
| Fall rule was total tilt > 70°; `launch_max_pitch_deg` was total tilt | fall = \|roll\| or \|pitch\| ≥ 70°; `launch_max_pitch_deg` is \|pitch\|, `launch_max_tilt_deg` is tilt |
| `stage_policy` put deploy.yaml only in `params/` (worked, but contradicted the docstring) | copied next to `final.pt` and into `params/` |
| A fall during the settle crashed `metrics()` (empty array `.max()`) | empty run windows give NaN; reason "fell during the settle" |
| Workers used `fork` (fails on Windows) after building the runtime in the parent | `spawn` by default; the parent only reads the checkpoint to count parameters |
| Reports written in the platform encoding (cp1252 on Windows fails on "—") | all files written as UTF-8 |
| `policy_params` counted only `.mlp` (None for TorchScript, no estimator) | all actor parameters for MLP and TorchScript; extra saved nets listed separately |

Tests: `python -m pytest tests/leaderboard -q` (23 tests, no rollouts needed).

## Results (v2, full suite, 8 Monte-Carlo worlds)

Three team checkpoints, same script, same settings. All three `deploy.yaml`
files share the same actuator model (wheel 14 N·m, 45 rad/s no-load). They differ
only in the command limits.

| | B: Rith (RPCUniform `model_2499`) | Umang (VPIES `model_1800`, TorchScript) | Soumil (Phase 3 `model_7299`, estimator + MLP, TorchScript) |
|---|---|---|---|
| deploy.yaml `lin_vel_x` / `lin_vel_y` / `ang_vel_z` max | 4.0 / 1.0 / 1.0 | 3.0 / 0.3 / 1.0 | 4.0 / 0.5 / 1.0 |
| **top speed (1 s avg)** | 3.22 m/s | 3.06 m/s | **3.80 m/s** |
| **100 m time** | 31.9 s | 33.3 s | **27.2 s** |
| max trackable constant speed | 3.5 (holds 3.20 at 4.0) | 3.0 (3.05 at any higher command) | **4.0 (3.77 at 4.0)** |
| 10 kg dash | falls at 4.3 s (pitch 74°) | falls at 32.5 s (trunk, 90.7 m) | **finishes, 29.3 s** |
| **stability** | FAIL 18/23 | FAIL 22/23 | **PASS 23/23** |
| standing 250 N push | falls (both sides) | ok (peak vy 0.92) | ok (peak vy 0.93) |
| curbs (6) / blocks | 1 cleared, falls / falls at 42% | 6 / 100% | 6 / 100% |
| self-collision contacts | 923 | 34 | **0** |
| Monte-Carlo worlds without a fall | 8/8 | 7/8 | 8/8 |
| min joint-limit margin | −0.074 rad | −0.052 rad | −0.028 rad |
| CoT abs / pos (dash) | 0.449 / 0.448 | 0.479 / 0.478 | 0.478 / 0.443 |
| lateral drift over 100 m | 3.10 m | 1.02 m | **0.20 m** |
| in-place lateral 0.5 m/s, vy error | 0.50 (does not move sideways) | 0.30 of 0.3 (does not move) | 0.24 / 0.05 (moves; weaker to the left) |
| in-place yaw 1 rad/s, wz error | 0.61 | 0.50 | **0.22** |
| yaw at speed, 1 rad/s (L / R ratio) | 0.61 / 0.86 | 0.68 / 0.62 | 0.66 / 0.75 |
| actor size / inference | 0.351 M / 0.38 ms | 0.387 M / 0.69 ms | 0.469 M / 0.44 ms |
| sim score (gated) / ungated | 0 / 65.7 | 0 / 68.4 | **82.4 / 82.4** |

**How Soumil gets above the 3.44 m/s rolling limit.** At a 4.0 m/s command
(8 s, steady state after 3 s):

| | B | Soumil |
|---|---|---|
| base forward speed | 3.20 m/s | 3.77 m/s |
| mean wheel speed → rolling speed | 38.4 rad/s → 3.30 m/s | 37.9 rad/s → 3.26 m/s |
| leg joint motion (mean std) | 0.001 rad (legs frozen) | 0.068 rad (legs moving) |
| base height std | 0.1 mm | 2.1 mm |
| mechanical power | 318 W | 396 W |

The wheels spin no faster than B's. The extra ~0.5 m/s comes from the legs,
which is the leg-assisted gait the RPCGait experiment is trying to produce.
His Phase 3 recipe produced it from Stage 3 stair stepping, energy terms and
self-collision on.

Notes:

- B's verdict did not change from v1 to v2: the same 5 gate failures, 18/23, ungated 65.7.
  The v1 doc said `dash100_pl10` "rolls over". With the roll/pitch rule it is a
  **pitch** fall (74° at 4.3 s).
- Neither B nor Umang moves sideways on a pure lateral command: the vy error
  equals the command.
- Soumil's remaining weak points:
  - joint limits are still crossed (−0.028 rad), so the hardware component is 0.45;
  - lateral +0.5 m/s is weak (moves left at only ~0.26 m/s);
  - yaw drift at speed is 0.06 rad/s, vs ~0.02 for the others;
  - his positive-power CoT (0.443) is lower than his abs CoT (0.478): the legs
    do some braking work each stride.

## Umang v2 (`umang2/model_1200_jit.pt`, VPIES, run `v2M_warm_v2S1999`)

Its `deploy.yaml` caps `lin_vel_x` at **2.0 m/s** (Trap A). So it was run twice:

- as submitted (`umang2_1200`), where the dash and the high-speed gate scenarios
  only command up to 2.0 m/s;
- with `--vmax 4.0` (`umang2_1200_v4`), the same throttle B and Soumil get.
  This is the fair comparison.

| | B (Rith) | Umang v1 (1800) | Umang v2 (1200), as submitted (cap 2.0) | Umang v2 (1200), `--vmax 4.0` | Soumil (7299) |
|---|---|---|---|---|---|
| top speed | 3.22 | 3.06 | 2.14 | 3.09 | **3.80** |
| 100 m time | 31.9 s | 33.3 s | 49.6 s | 32.9 s | **27.2 s** |
| max trackable speed | 3.5 (3.20 real) | 3.0 (3.05 real) | 2.0 | 3.25 (3.08 real) | **4.0 (3.77 real)** |
| stability | FAIL 18/23 | FAIL 22/23 | PASS 23/23 | **PASS 23/23** | **PASS 23/23** |
| 10 kg dash | falls 4.3 s | falls 32.5 s | 52.5 s | **33.5 s** | **29.3 s** |
| self-collision contacts | 923 | 34 | 0 | **0** | **0** |
| Monte-Carlo worlds without a fall | 8/8 | 7/8 | 8/8 | 8/8 | 8/8 |
| min joint-limit margin | −0.074 | −0.052 | −0.014 | −0.052 | −0.028 |
| CoT abs (dash) | 0.449 | 0.479 | 0.372 (at 2 m/s) | 0.470 | 0.478 |
| lateral drift over 100 m | 3.10 m | 1.02 m | 0.59 m | 2.08 m | **0.20 m** |
| in-place lateral 0.5 m/s, vy error | 0.50 (no motion) | 0.30 of 0.3 (no motion) | 0.50 (no motion) | 0.50 (no motion) | **0.24 / 0.05** |
| in-place yaw 1 rad/s, wz error | 0.61 | 0.50 | 0.28 / 0.38 | 0.28 / 0.38 | **0.22 / 0.23** |
| yaw at speed 1 rad/s (L / R) | 0.61 / 0.86 | 0.68 / 0.62 | 0.78 / 0.98 (at 1.8 m/s) | 0.62 / 0.84 | 0.66 / 0.75 |
| sim score (gated) | 0 | 0 | 63.4 | 69.5 | **82.4** |

Notes:

- Umang v2 fixes v1's 10 kg dash failure and its two push self-collisions, and passes
  the whole gate even at a 4.0 m/s throttle.
- Speed is unchanged from v1 (saturates at ~3.07 m/s, rolling only).
- It still does not move sideways on a pure lateral command.
- Submitted as-is, the 2.0 m/s `deploy.yaml` cap costs it ~17 s on the 100 m.
  The cap is either stale (written at train start) or the curriculum's level at
  that point; it should be [−1, 3.0] or more before any submission.
- Soumil (7299) remains first: 0.7 m/s faster than everyone else, same 23/23.
