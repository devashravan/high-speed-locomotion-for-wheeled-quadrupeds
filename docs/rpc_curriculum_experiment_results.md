# DHAV-1W Curriculum Experiment: AttnWalk vs Speed Curriculum vs Uniform

Nov 4, 2026 · Rith

Living version: https://claude.ai/artifact/J8uJCmd34uXjmNep6UAj1M

## Summary

The AttnWalk reward-predicted curriculum did not beat a simple tracking-gated speed curriculum: all three arms reach the same actuator-limited top speed (about 3.1–3.2 m/s), and AttnWalk turned worst because it learned to avoid hard yaw tasks.

- **What was tested:** three curricula on the same network, rewards, terrain and PPO settings, each trained from scratch for 2500 iterations (seed 42, 1536 envs). Only the way commands and terrain are chosen differs.
- **Biggest finding of the run:** the earlier collapses (first A run, ablation A5) were caused by `base_height` measured in world z, which punished the robot for standing on raised terrain. Measuring height above the ground fixed it; all three arms trained stably.
- **Best policies:** A (RPCBaseline `model_2000`) and B (RPCUniform `model_2499`). Both are fast, fall-free on flat ground, bumps and with a 10 kg payload, and have no self-collisions.
- **Gaps in every policy:** weak steering at speed (each drifts about 0.1–0.2 rad/s to one side and turns mostly in that direction), no stair climbing (10 cm steps), and a calf joint parked on its hard stop.
- **Recommendation:** submit B as `final.pt` for now, with its `deploy.yaml` speed range fixed. The next training run should target turning at speed, left–right symmetry, joint limits and stairs.

## Setup

The three arms differ only in the curriculum; network, observations, actions, rewards, terrain types, PPO, seed and budget are identical.

| Arm | Task id suffix | How commands and terrain are chosen |
| --- | --- | --- |
| A — RPCBaseline | `RPCBaseline-Phase1` | Forward speed cap starts at 0.5 m/s and rises 0.1 m/s when tracking near the cap is good and falls are under 8% (flat column only); terrain level moves up when a robot covers ≥ 80% of the commanded distance without falling, down on a fall or < 40%. Keeps the baseline's command lanes (25% at-cap, heading, 15% standing). |
| C — RPCAttnWalk | `RPCAttnWalk-Phase1` | AttnWalk eqs. 9–12: a GRU over the task history predicts each task's reward; weights w ← clip(w + 0.2·r̂, 0, 1), sampling ∝ w + 0.01. 5000 tasks = 20 \|vx\| bins (0–4 m/s) × 5 \|vy\| × 5 \|yaw\| × 10 terrain levels. Starts on the easy corner (\|vx\| ≤ 1, level ≤ 1). One task = one 7 s command segment. |
| B — RPCUniform | `RPCUniform-Phase1` | Same 5000-task space as C, sampled uniformly; no predictor. Control arm for C. |

**Identical in all arms:**

- Plain MLP actor and critic; 360-d actor observation, 16 actions (12 leg positions, 4 wheel velocities).
- PPO from xTerra's `rl_cfg.py` (entropy 0.01, no std cap), 1536 envs, 2500 iterations, seed 42, from scratch.
- `model_N.pt` and `params/deploy.yaml` in xTerra's format; writer and sim2sim untouched.

**Shared fixed base (changes from xTerra's Phase1, applied to all arms):**

1. Terrain: the 2 m cliff column replaced by 2–10 cm discrete obstacles (same share).
2. Forward tracking kernels sized to 4 m/s (`std_max` 1.6 and 1.08).
3. Yaw: tracking std fixed at 0.5, plus a linear yaw term (weight 0.5).
4. `directional_progress` capped at 1.05 × commanded speed.
5. `fell_over` termination at 70° tilt.
6. `base_height` measured above the terrain (9-ray sensor), error capped at 0.15 m.
7. Penalty caps on `no_command_motion`, `soft_landing`, `lin_vel_z`, `ang_vel_xy`.

Fixes 6 and 7 come from Umang's commit `4877124` and were added after the first A run collapsed (next section).

## First-run collapse and the base\_height fix

The first A run learned well until iteration \~1100 (speed cap 2.3 m/s, 8% falls at the cap), then collapsed: by iteration 1450 falls at the cap reached 57%, the cap was demoted to 1.7 m/s and mean reward went negative. Ablation A5 had collapsed the same way at terrain level 3–4.

![World-z height penalty grew with terrain level until the first run collapsed](img/rpc_experiment_height_penalty.png)

*Source: TensorBoard, arm A: first run (00-26-14_rpc_RPCBaseline) vs re-run (02-12-24_rpc2_RPCBaseline), every 100 iterations.*

**Cause:** `base_height` (weight −5, squared error) measured the trunk in **world z**. On slope and obstacle tiles the ground itself is higher, so a robot standing correctly on a raised platform was scored as "too high". The penalty grew with terrain level and became the largest reward term; value loss (0.04 → 0.45), action noise (std 0.54 → 0.80) and falls rose after it. Measured in sim, standing still on the slope column:

| Terrain row | Height above ground (m) | World z (m) | Old penalty / step | New penalty / step |
| --- | --- | --- | --- | --- |
| 0 (flat) | 0.40 | 0.40 | 0.05 | 0.02 |
| 4 | 0.40 | 1.32 | 0.77 | 0.002 |
| 12 | 0.40 | 3.16 | 8.2 | 0.01 |
| 19 | 0.40 | 4.77 | 20.8 | 0.02 |

**Fix:** height measured above the terrain by a 9-ray sensor under the base, error capped at 0.15 m, plus Umang's penalty caps. Arm A's terrain rule was also changed: mjlab's rule promoted any robot that drove 12 m, even if it then fell.

**What the earlier diagnosis got wrong:** the A5 collapse had been blamed on the 2 m cliff column, and the rising action noise on PPO settings. Both were symptoms; Umang's runs with unchanged PPO did not collapse once this reward was fixed. xTerra's own baseline still has the world-z version.

## Training results (TensorBoard)

All three re-runs trained stably for 2500 iterations with no collapse; they differ in what they practised, so their training metrics are not directly comparable (evaluation follows).

| Metric (end of run unless noted) | A — RPCBaseline | C — RPCAttnWalk | B — RPCUniform |
| --- | --- | --- | --- |
| Collapse | none | none | none |
| `base_height` reward | −0.04 | −0.03 | −0.03 |
| Value loss | 0.10–0.14 | 0.15–0.25 | \~0.13 |
| Action std (start of plateau → end) | 0.50 → 0.72 | 0.51 → 0.73 | 0.50 → 0.71 |
| Speed cap / commanded speed | cap 2.8–2.9 m/s from it 1400 | \~70% of samples at \|vx\| ≥ 2.4 m/s | uniform 0–4 m/s |
| Terrain | mean level 10.7 / 19 | levels 0–4 chosen \~64% | uniform |
| Segments without a fall | 85–92% at the cap | 97% (it 1000) → 75% (it 2499) | \~71% |

**A:** the speed cap rose 0.5 → 2.8 m/s by iteration 1400 and stayed there; at the cap the tracking error was 0.45–0.5 m/s, so the real speed was about 2.3–2.4 m/s. Terrain climbed on every column (obstacles \~12, flat \~11.6, slopes \~11, rough \~9).

**C:** the curriculum worked as designed: about 900–1100 of 5000 tasks active, \~83% of weights at 0, never collapsed to uniform (the target-centring fix held). It trained at higher speed than A, but 71–80% of its samples were in the lowest yaw bin (0–0.2 rad/s): it learned to avoid turning tasks.

**B:** worst training signals (most falls, lowest returns), as expected from sampling 4 m/s on level-9 terrain from the start.

**Shared issue:** action std drifts up from \~0.50 to \~0.72 in every arm, the same in all three. It did not break the runs but may explain why late checkpoints are not always the best.

## Evaluation stage 1: flat speed and turning

On flat ground no curriculum wins on speed: every arm and checkpoint flattens at 3.0–3.2 m/s, set by the wheels (40 rad/s × 0.086 m = 3.44 m/s free spin), and no forward run fell. Turning in place is where they differ, and C (AttnWalk) turns worst.

![All three curricula top out at 3.0-3.2 m/s, just under the wheel limit](img/rpc_experiment_speed_tracking.png)

*Source: analysis/rpc_eval/flat/*_2499/runs.csv (eval_policy_dhav1w.py, flat, forward axis).*

Turning in place (commanded yaw rate → achieved, rad/s; X = fell):

| Checkpoint | −1.5 | −1.0 | −0.5 | +0.5 | +1.0 | +1.5 | Mean yaw error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A model\_2000 | −1.50 | −0.94 | −0.25 | +0.10 | +0.17 | +1.26 | **0.31** |
| A model\_2499 | −0.18 | −0.09 | −0.11 | +0.23 | +0.11 | +1.02 | 0.72 |
| B model\_2499 | −0.76 | −0.40 | −0.03 | 0.00 | +0.30 | +0.50 | 0.67 |
| C model\_2499 | −0.50 | −0.33 | 0.00 | 0.00 | +0.28 | +0.62 | 0.71 |
| C model\_2000 | +0.01 X | −0.02 X | −0.01 | 0.00 | +0.27 | +0.71 | 0.87 |
| C model\_1400 | −0.34 | −0.03 | 0.00 | +0.11 | +0.31 | +0.08 X | 0.89 |

- **Speed tracking mid-range:** C model\_1400 overshoots badly (2.0 → 2.82 m/s); B model\_2499 is the most accurate (2.0 → 2.19, 1.5 → 1.60).
- **Checkpoint spread is large:** A's mean yaw error is 0.68 / 0.31 / 0.72 at iterations 1400 / 2000 / 2499, so small gaps between arms are within noise; C's near-zero response at ±0.5 rad/s is not.
- **Selected for stages 2–4:** A model\_2000 (best turning, highest top speed) and B model\_2499 (most accurate speed).

## Evaluation stages 2–3: terrain and payload

Both candidates handle 10 cm bumps and a 10 kg payload from a standing start without falling, and both fail 10 cm stairs; B is steadier, A slightly faster but less precise.

**Stage 2 — terrain at up to 2 m/s** (`--stair-height 0.10 --uneven-height 0.10`):

| Test | A model\_2000 | B model\_2499 |
| --- | --- | --- |
| Uneven, 1.0 m/s | 1.01 m/s, slip 0.20 | 0.98 m/s, slip 0.16 |
| Uneven, 2.0 m/s | 2.14 m/s, slip 0.46 | **2.00 m/s**, slip 0.31 |
| Flat, 2.0 m/s | 2.41 m/s (overshoot) | 2.19 m/s |
| Stairs, 0.5 m/s | stuck at first step | stuck at first step |
| Stairs, 1.0 m/s | stuck after 2 steps (0.23 m up) | stuck (0.11 m up) |
| Stairs, 1.5 / 2.0 m/s | **falls** / **falls** | **falls** / **falls** |
| Turn in place, −1.0 / +1.0 rad/s | −0.95 / +0.27 | −0.41 / +0.38 |

Stairs fail because the training terrain has none: the 2–10 cm scattered obstacles can be rolled over or around, but a full-width step needs the legs lifted. Wheel slip of 1.5–1.9 on stairs = wheels spinning against the riser. The yaw rows were identical on every terrain, so turning was only tested on the flat spawn area.

**Stage 3 — 10 kg payload, centre of mass +14 cm, standing start** (training randomised only up to +10 cm):

| Command (m/s) | A speed | A pitch rms | A height (m) | B speed | B pitch rms | B height (m) |
| --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 1.03 | 0.07 | 0.42 | 1.08 | 0.09 | 0.41 |
| 2.0 | 2.25 | 0.01 | 0.40 | 2.19 | 0.01 | 0.40 |
| 3.0 | 3.03 | 0.12 | 0.40 | 3.01 | 0.01 | 0.42 |
| 3.5 | 2.96 | **0.21** | **0.35** | 3.02 | 0.01 | 0.42 |

No falls for either. The payload costs almost no top speed. At 3.5 m/s A pitches, sinks 7 cm and yaws 0.25 rad/s uncommanded; B stays level and straight.

## Evaluation stage 4: turning at speed, self-collision, hardware (sim2sim)

Both are safe and equally fast at 3 m/s, with zero self-collisions, but neither steers well: they are mirror images, A drifting and turning left, B drifting and turning right. Every run reports "Overall: FAIL" from hardware checks, not from falls.

| sim2sim, 15 s per run | A model\_2000 | B model\_2499 |
| --- | --- | --- |
| 3.0 straight: speed | 3.12 m/s | 3.06 m/s |
| 3.5 straight: speed | 3.19 m/s | 3.15 m/s |
| Uncommanded yaw at 3.0 / 3.5 | +0.09 / +0.21 rad/s (left) | −0.10 / −0.20 rad/s (right) |
| Turn left at 3.0 (cmd +0.5) | **+0.32** | +0.07 |
| Turn right at 3.0 (cmd −0.5) | −0.09 | **−0.40** |
| Falls | none | none |
| Self-collision | none (closest 6–10 cm) | none (closest 3.8 cm, right turn) |
| Max pitch / roll | 0.04–0.09 / 0.04–0.10 rad | 0.01–0.03 / up to 0.17 rad |
| Body height at 3.5 | sinks to 0.41 m | holds 0.45–0.48 m |
| No wheel loaded at 3.5 | 10% of the run | 18% (bouncing) |
| Calf joint vs hard stop | touches (0–3 mrad) | past it (11–17 mrad) |
| Torque power above 25 Hz | up to 21% (calf) | ≤ 7% (wheels) |
| Mean power / cost of transport | 321 W / 0.46 | 320 W / 0.46 |

**Hardware FAILs, explained:**

- **Actuator saturation (both, 100% of every run):** all four wheel motors sit on the torque–speed bound at \~39 of 45 rad/s no-load. This is physics at top speed, and it removes the torque headroom needed to steer.
- **Joint-limit margin (both):** a calf joint parks on (A) or past (B) its mechanical stop. On the robot this means hitting the end stop repeatedly.
- **Torque spectral content (A worse):** energy above the 25 Hz control Nyquist will not reproduce on hardware with real latency and filtering. The "flight phase" of 8–18% is mostly wheel-contact flicker (\~400 touchdowns per second), not real hopping: mean load stays 0.98 × body weight.

Run folders: `analysis/rpc_eval/s2s/RPCBaseline_2000_*` and `RPCUniform_2499_*` (`summary.md`, `metrics.json`, `report.pdf`).

## Analysis

**Is AttnWalk better than the baseline curriculum? No, on this task.** It matches A and B on top speed, tracks mid-range speeds no better, and turns worst. C vs B also shows no benefit from the reward predictor. This is a valid negative ablation result for the report.

**Why AttnWalk lost:**

- **Top speed is set by the plant, not the curriculum.** All arms reach 3.0–3.2 m/s against a 3.44 m/s wheel free-spin limit, so a curriculum that pushes speed harder (C sampled 2.6–4 m/s most of the time) gains nothing on flat ground.
- **The predictor favours what the policy already does well.** With a centred target, tasks above the fleet average gain weight. Yaw-heavy tasks earned less reward per second, so C pruned them: 71–80% of its samples had |yaw| ≤ 0.2 rad/s, and it never learned to turn.
- **One-hot tasks share nothing.** 5000 independent task weights with \~45 events each over the run; tasks near the frontier are rarely re-evaluated.

**Why steering fails at speed (all arms):**

1. At 3 m/s every wheel motor is on its torque–speed limit, so the policy cannot speed up the outer wheels; turning requires slowing the inner wheels, which none learned.
2. Training rarely combined full speed with yaw: A's at-cap lane keeps the sampled yaw but is mostly straight driving; C avoided yaw; B spread effort thinly.
3. Each policy settled into a left–right asymmetry (a constant yaw bias of \~0.1 rad/s at 3 m/s, \~0.2 at 3.5) and turns well only in its bias direction. Nothing in training enforces mirror symmetry.

**Caveats:** one seed per arm; checkpoint-to-checkpoint spread within an arm (A's yaw error 0.31–0.72) is as large as some between-arm gaps; turning in place was only tested on the flat spawn area; the payload height (+14 cm) is slightly outside the training range (+10 cm).

## Submission decision and open risks

**Proposed `final.pt`: B (RPCUniform `model_2499`)**, narrowly ahead of A (RPCBaseline `model_2000`). Not yet confirmed by the team.

| Criterion | A model\_2000 | B model\_2499 |
| --- | --- | --- |
| Flat speed tracking | overshoots mid-range | accurate |
| Top speed (unloaded / 10 kg) | 3.23 / 2.96 m/s | 3.20 / 3.02 m/s |
| 10 cm bumps | pass, more slip | pass |
| 10 cm stairs | fail | fail |
| Payload at 3.5 m/s | sinks, pitches, drifts | stable |
| Turning at speed / drift | turns left only, drifts left | turns right only, drifts right |
| Self-collision | none | none |
| Hardware warnings | high-frequency jitter | calf past its stop |

**Before committing `final.pt`:**

- [ ] Regenerate the run's `params/deploy.yaml` with xTerra's unchanged writer so `twist_command.lin_vel_x` shows the trained envelope (Trap A: B already records \[−1, 4\]; A recorded the start range \[−0.5, 0.5\]).
- [ ] Commit `final.pt` (plain MLP, loads with xTerra's sim2sim) and confirm the runner files match.
- [ ] Send the two evaluator questions to xTerra (TorchScript `final.pt`? does `twist_command` clamp commands?).

**Open risks:**

- A human driver will have to counter a steady \~0.1–0.2 rad/s yaw drift for the whole 100 m dash.
- Right or left turns at speed (depending on the policy) respond at only \~20% of the command.
- Any stair or curb course step will stop or tip the robot.
- A calf joint resting on or past its hard stop may wear or damage the real joint.

## Next training run

The next run should target the four gaps every policy shares, starting from the fixed base (keep the base\_height fix) and the A curriculum, with no architecture change.

| Gap | Proposed change | Where it goes (file map) |
| --- | --- | --- |
| Weak turning at speed | Command lane that pairs speeds near the cap with yaw ±0.5–1.0 rad/s and vy = 0 | `..._env_cfg.py` command lanes / `mdp/commands.py` |
| Left–right yaw bias | Mirror (left–right) data augmentation or a symmetry loss, so both turn directions are learned equally | `rl/` + `rl_cfg.py` |
| Calf joint on its hard stop | Penalty for joint positions near their limits (soft-limit term) | `mdp/rewards.py` + weight in `..._env_cfg.py` |
| No stair climbing | A step-like terrain column (Umang's curb rings, 2 → 12 cm), replacing part of the obstacle share | `..._env_cfg.py` terrain + `mjlab/terrains/` |
| Late action-noise drift (secondary) | Only if it still climbs after the above: cap policy std (e.g. 0.6) or entropy 0.005 | `rl_cfg.py` |

Also worth adding: Umang's straight-dash-from-standing episodes for the speed gate (closer to the 100 m dash), and his NaN observation guard for long runs. Evaluate each candidate with the same four stages, with Stage 4 extended to turns at 2 and 3 m/s in both directions and a stairs pass.
