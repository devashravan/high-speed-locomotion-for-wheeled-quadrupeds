# Soumil (soumil_old) vs stride3: why his gait is cleaner, verified against code

Rith, 7 Nov 2026. Moved here from the claude.ai project doc
`claude/soumil-gap-analysis.md` (same content, plus section 5: what was
implemented).

**What was read:**

- all 8 reports and notes on `origin/soumil_old`, plus `CHANGES.md` and `runs/p3_s3/README.md`;
- his actual `phase3_env_cfg.py`;
- our `new_env_cfg.py`, `highspeed_run_*`, `highspeed_stride*` and `rewards.trot_gait`;
- `docs/doc.md` §11–13.

**Not read:** `docs/superpowers/plans/2026-11-06-clock-teacher-distilled-student.md`. It was pushed after our last fetch, and the repo is private.

## 0. Corrections to the 6 Nov list (doc.md §13.4)

The following are **not** in Soumil's training config. They come from his *literature notes* (CTBC, IsaacLab Spot), not from what he trained:

- `air_time_variance`;
- a ~10 cm swing-clearance reward;
- zero wheel velocity in swing;
- `action_curvature`.

Two more items are **the same on both sides**:

- **Actuator delay:** both use `DHAV1W_ARTICULATION_DELAYED`. Soumil's legs have 1–4 steps of delay; wheel delay was tried and reverted.
- **The diagonal GaitReward:** he only used it for sideways motion (`lateral_trot_sync`, stage 6), and as `bound_gait` in stage 5. Our `trot_gait` is the same kernel.

Two corrections to our own doc.md §13.3, from measurements on 7 Nov (§6):

- **It is not a 1–2 cm skim.** Counting only real swings (≥ 40 ms in the air; one per stride per wheel), `model_1500` lifts its wheels 4.5 cm on flat ground, 4.0 cm on 10 cm uneven ground and 3.2 cm with 10 kg. The "1.5–1.8 cm wheel height oscillation" was the standard deviation of wheel height, which a 4.5 cm swing with 75% stance produces. The real problem is narrower: swings stay at the lowest height that keeps the stroke going, which is too low for 10 cm bumps (knees clip) and drops further with payload.
- The 7.5 Hz body bounce is at twice the 3.75 Hz stride, which is what a trot does (one bounce per diagonal stance). It is not a buzz by itself.

## 1. The honest framing: different regimes

| | Soumil 7299 / 7800 | stride3 1500 |
|---|---|---|
| Speed | ≤ 3.7–3.8 m/s | 4.8–5.2 m/s |
| Locomotion on flat | **rolling**, 4 wheels down | flying trot / skim, **35–43% no wheel down** |
| Where the visible "gait" is | stairs, ≤ 1 m/s, riser-triggered steps | every stride at speed |
| Running stage | Stage 5 (bound, cap 6): **no result reported** | this is what we are |

Most of his "perfect gait and stability" is rolling, which is stable for free. His one attempt at the running regime (Stage 5) has no reported result. The day after it, he wrote a clock-teacher → student plan, which his own `CHANGES.md` describes as "Plan B if the bound does not emerge from rewards". That suggests *(inference)* he hit the same wall. **No one on the team has a clean running gait yet.**

## 2. What he really did that we don't

1. **Hard structure instead of penalties.**
   - Symmetry was built into the network: `μ(s) = ½[f(s) + M_a f(M_s s)]`.
   - Post-hoc, on 7299, with no retraining, it cut the 12 s drift from 14.6 m to 0.4 m.
   - We dropped it because "an equivariant actor cannot trot". That is only true **at an exactly symmetric state**. A running state is asymmetric, so the wrapper does not forbid a trot.
   - Our symmetry loss is already ≈ 0.0035, so `f(Ms) ≈ M f(s)`, and the wrapper should change our trot very little while removing the −0.34 m/s bias.
2. **Rewards that are positive, bounded and tracking-multiplied; few heavy penalties.**
   - At 7299 the largest penalty was −0.28 per step, against roughly +4.6 per step positive.
   - Stride3 stacks `roll_lowpass` −25, `hip_tuck` −20, `tilt_margin` −10, `calf_end_stop` −10, `self_collision` −3, `landing_descent` −2·g, `touchdown_rim_match` −1.5·g, `calf_speed_reserve` −1·g and `swing_height` −1. `leg_terrain_contact` is the largest per episode (−51).
   - His own diagnosis (`hop_vs_walk_diagnosis.md`): symmetric per-step penalties make the **shortest, smallest motion** the optimum. For him that was the 0.12 s hop; for us it is the lowest swing that keeps the stroke going (~4 cm, too low for 10 cm bumps).
3. **A reward audit before each change** (Stair gait analysis §3). Ours for the skim is §3 below.
4. **The bounded energy bonus** `K_track·exp(−CoT/0.4)` at +0.5. Ours is scaled off at g = 1 (so was his, in Stage 5). CoT is 0.78 for us against 0.46 for him (at 3.1 m/s).
5. **Privileged triggers where the terrain needs a skill.** He uses a riser flag. Our rough-ground dashes have no trigger, and nothing pays for clearance over bumps, so the knees hit (`leg_terrain_contact`).
6. **Checkpoints picked by a sim2sim test suite of gait and stability tests:** stairs, obstacle course, drift, a 250 N push. We pick ours by speed.
7. **Lower exploration once the gait exists** (Stage 2: entropy 0.005 → 0.003, after finding that his at-cap training falls were exploration noise, not failures of the deterministic policy). stride3 runs entropy 0.008 with the action std sitting at its 0.5 cap and ~11% at-cap falls.

## 3. Reward audit: why nothing in stride3 asks for a higher swing

| Term | Effect on lifting the wheel higher |
|---|---|
| `stance_stroke` (+2.25) | pays the stroke whatever the swing height; the cheapest stroke is a fast, low recovery |
| `swing_height` (−1, (peak/3 cm − 1)²) | 6 cm costs as much as 0 cm; there is no positive pay for clearance |
| `trot_gait` (+1·g) | timing only; any lift counts as "air" for the contact sensor |
| `calf_speed_reserve`, `calf_end_stop` | charge the fast calf fold a high step needs |
| `tilt_margin`, `roll_lowpass`, `landing_descent` | every body motion and every landing costs; fewer and smaller is cheaper |
| `energy_eff` | off at speed |
| nothing | pays terrain-relative clearance during swing |

## 4. Plan, cheapest first

0. **No training.** Wrap stride3 `model_1500` with `scripts/mirror_policy.py` and run `stride_diag` and the proxy. Check drift, that the trot still launches from rest, stroke and top speed.
1. **`HighSpeedStride3Gait` reward fix** (warm start from 1500 or 1700).
2. **Phase C (CaT), already implemented**, to take the hardware limits out of the penalty stack.
3. **A gait-quality gate in checkpoint selection.**
4. **Get Soumil's clock-teacher plan**, and his Stage 5 `top_speed.py` numbers, if he has them.

## 5. What was implemented (7 Nov)

All additive: no existing task, config or MDP term changes behaviour. Same
observations, actions, network and `deploy.yaml` contract as stride3, so
stride3 `model_1500` warm-starts both new tasks.

| | Change | Soumil precedent |
|---|---|---|
| M1 | **Mirror-equivariant actor** (`actor.mirror = True`, `VelocityEstimatorMLPModel`, already in the repo, off since `highspeed_run` trot): task `...Stride3GaitMirror...` | Phase3 Stage 4 |
| M2 | Mirror augmentation kept instead (stride3's symmetric PPO, at its final stage from update 0): task `...Stride3Gait...`, the ablation of M1 | — |
| G1 | `swing_height` cost (3 cm target) → **`swing_clearance`** (+3.0 × g): positive per-touchdown pay `clip(peak / 6 cm, 0, 1)`, terrain-relative; air phases < 40 ms (stance flicker) are not swings | audit method (Stair gait analysis §3) |
| G2 | `stance_stroke` → **`stance_stroke_cleared`**: backward stroke × `0.5 + 0.5·clip(last swing / 5 cm, 0, 1)` per wheel; `trot_gait` → **`trot_gait_cleared`**: × mean `clip(last swing / 5 cm, 0, 1)` | "pay for a real attempt" (`riser_lift`) |
| G3 | **`energy_eff_run`** (+0.25 × g): bounded tracking-gated CoT bonus at speed, `exp(−CoT/0.8)` | Stage 2 `energy_eff` (inference: kept at speed) |
| G4 | `calf_end_stop` −10 → −30; `hip_tuck` limit 0.2 → 0.15 rad | hardware margins |
| E1 | `entropy_coef` 0.008 → 0.003 (std cap 0.5 unchanged) | Stage 2 |
| T1 | `scripts/mirror_policy.py`: post-hoc mirror wrapper for any JIT export (repo mirror maps, any history) | Stage 4 tool |
| T2 | `scripts/stride_diag_dhav1w.py`: swing lift per wheel (air runs ≥ 40 ms), `vy_mean`, and a **gait gate** (lift p50 ≥ 5 cm on the dash and on 10 cm uneven at 5 m/s, \|vy\| ≤ 0.1, \|roll\| ≤ 2°, no falls, no self-contacts) | test-suite gating |

Everything in G1–G3 is scaled by the speed gate g (0 up to a 3.2 m/s
command), so rolling, stairs and low-speed behaviour see the stride3
rewards unchanged.

Not done (not Soumil's, or deliberately left out): the clock teacher →
student distillation; CaT on the 6-frame network (exists for 16 frames as
Phase C); the Stage 5 hold-wheel bound (caps speed below 4.8 m/s); the
riser flag is already in every stride task through `new_env_cfg.py`.

Verification and commands: `docs/doc.md` §14.

## 6. Measurements behind the changes (7 Nov, cloud CPU, MuJoCo 3.10.0)

**Mirror wrapper on stride3 `model_1500`, no training** (`scripts/mirror_policy.py`,
then `scripts/stride_diag_dhav1w.py --vmax 5.5 --only dash uneven_v5`):

| | `model_1500` | mirrored `model_1500` |
|---|---|---|
| 100 m dash from standing | 21.78 s | 21.82 s |
| cruise / stride | 4.95 m/s, 3.83 Hz | 4.95 m/s, 3.84 Hz |
| no wheel down | 37% | 38% |
| time to 5 m/s from rest | 6.74 s | 6.66 s |
| mean vy on the dash | −0.011 m/s | 0.000 m/s |
| max lateral deviation: dash / uneven 5 m/s / 10 kg dash | 0.13 / 0.26 / 0.22 m | **0.06 / 0.19 / 0.05 m** |
| falls, self-contacts | 0, 0 | 0, 0 |

The mirrored actor launches into the same trot from rest and keeps the speed:
the "cannot break symmetry from rest" concern does not show up in MuJoCo.
Exact equivariance of the wrapper and of the trained export: error 0.0.

**Swing lift of `model_1500`** (wheel-centre peak over the higher of lift-off
and touchdown height, air runs ≥ 40 ms; one swing per stride per wheel):
flat dash p50 4.5 cm (FL 4.7, FR 5.0, RL 4.0, RR 4.1), 10 cm uneven at 5 m/s
4.0 cm, 10 kg dash 3.2 cm. In the training env (reward probe, envs at full
speed gate) the terrain-relative clearance at touchdown is p10 1.4–2.0 /
p50 3.4–3.9 / p90 5.6–5.8 cm. Hence the 6 cm target and 5 cm gate: the pay
has a slope over the whole range the policy uses today.

**Reward magnitudes at warm start** (weight × value, per second, fleet average,
`model_1500` in the GaitMirror training env): tracking x +1.18, stroke +0.24,
trot +0.19, swing clearance +0.18, running energy +0.04, `hip_tuck` −0.15,
`calf_end_stop` −0.09. The new terms steer; they do not swamp tracking.
