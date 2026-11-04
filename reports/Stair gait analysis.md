# Stair gait analysis — Stage 2, iterations 4600–5865 (model_5800)

Data: TensorBoard scalars of the three post-fix Stage 2 runs (07:17, 08:05, 10:19 on
2026-11-04), sim2sim stair tests of `model_5800` with a per-wheel height trace, and two
literature passes (`research_notes/Alternating stair gait/`).

## 1. What the training curves say (4600 → 5865, 8 bins)

| | 4758 | 5074 | 5391 | 5707 | 5866 | read |
|---|---|---|---|---|---|---|
| speed cap (m/s) | 3.30 | 3.50 | 3.60 | 3.44 | 3.52 | dipped at the 10:19 resume, recovering |
| falls at the cap | 0.13 | 0.10 | 0.11 | 0.11 | **0.083** | first time at the 0.08 gate |
| tracking error at cap (m/s) | 0.29 | 0.30 | 0.33 | 0.43 | 0.31 | fine |
| terrain level mean / max | 0.4 / 1.6 | 2.4 / 6.4 | 4.7 / 10.8 | 6.3 / 14.2 | 7.2 / 15.7 | steady +0.5 per 80 it |
| promoted / demoted | 0.42 / 0.11 | 0.52 / 0.12 | 0.53 / 0.12 | 0.42 / 0.15 | 0.48 / 0.13 | healthy |
| falls on stairs | 0.047 | 0.049 | 0.062 | 0.108 | **0.118** | doubled once risers passed ~7 cm |
| falls on flat / rough / slopes | 0.12 / 0.17 / 0.13 | 0.11 / 0.17 / 0.10 | 0.13 / 0.15 / 0.11 | 0.08 / 0.12 / 0.17 | 0.10 / 0.14 / 0.15 | flat |
| track x / yaw / y | 0.61 / 0.39 / 0.66 | 0.76 / 0.48 / 0.83 | 0.75 / 0.47 / 0.83 | 0.71 / 0.45 / 0.83 | 0.73 / 0.47 / 0.83 | plateau since ~5050 |
| energy_eff | 0.10 | 0.14 | 0.13 | 0.13 | 0.13 | stable, ~17 % of tracking |
| lift_limb_on_face | 3.2e-4 | 3.3e-4 | 3.9e-4 | 6.7e-4 | **7.5e-4** | ×2.3, but tiny |
| wheel_stumble | −2.2e-4 | −3.5e-4 | −5.1e-4 | −6.3e-4 | −7.5e-4 | mirrors lift_limb 1:1 |
| leg_terrain_contact | −2.9e-4 | −7.4e-4 | −3.7e-4 | −9.3e-4 | −1.5e-3 | growing with riser height |
| soft_landing | −0.068 | −0.096 | −0.106 | −0.101 | −0.109 | +60 %: harder landings |
| lin_vel_z | −0.028 | −0.035 | −0.046 | −0.037 | −0.042 | body bouncing more |
| base_height | −1.3e-3 | −1.6e-3 | −2.4e-3 | −2.7e-3 | −3.4e-3 | ×2.6 |
| joint_pos_limits | −0.003 | −0.008 | −0.012 | −0.013 | −0.015 | ×5: legs at range limits |
| flat_orientation | −0.013 | −0.016 | −0.020 | −0.025 | −0.024 | more pitch |
| entropy / std_min | 6.87 / 0.29 | 5.47 / 0.25 | 5.35 / 0.26 | 4.93 / 0.24 | 5.02 / 0.24 | settled |
| estimator loss | 1.9e-3 | 2.4e-3 | 3.1e-3 | 2.9e-3 | 3.1e-3 | +60 %, watch |

Per-step weighted penalties at 5866, largest first: joint_pos_penalty −0.28, action_rate −0.17,
smoothness −0.16, soft_landing −0.11, wheel_contact_cycles −0.10, off_direction −0.07,
ground_reaction_force −0.06, lin_vel_z −0.04, wheel_air_dwell −0.04, no_command_motion −0.04,
joint_deviation_hip −0.04. Sum ≈ −1.2 against ≈ +4.6 of positive terms.

Reading: speed, tracking and the curriculum are healthy. The stair-impact signatures
(soft_landing, lin_vel_z, base_height, joint_pos_limits, flat_orientation) all rose as the
risers passed 7 cm: the policy is clearing taller risers with harder, jerkier motions, not with
a better gait. The stepping rewards are two orders of magnitude below the pose/smoothness
penalties.

## 2. Stair tests of model_5800 (sim2sim, 4 m run-up, 20 steps, 1.5 m/s, no payload)

| | 8 cm / 35 cm treads | 8 cm / 20 cm | 10 cm / 35 cm | 10 cm / 20 cm |
|---|---|---|---|---|
| climbed | 12.7 steps (1.01 m), still climbing at 20 s | 3.3 steps, stuck | 3.7 steps, stuck | 2.5 steps, stuck |
| front lifts L / R | 16 / 16 | 3 / 3 | 5 / 7 | 5 / 4 |
| L→R lift lag (median) | 0.13 s | 0.10 s | 0.10 s | 0.14 s |
| swing duration (median) | 0.12 s | 0.35 s | 0.14 s | 0.30 s |
| pitch p95 / max | 15° / 20° | 21° / 23° | 18° / 33° | 21° / 23° |
| falls | 0 | 0 | 0 | 0 |

The two front wheels leave the ground within ~0.1 s of each other, i.e. within one swing: a
near-simultaneous double lift with a 15–30° nose-up pitch, not a left-then-right walk (lag
would be 0.3–0.5 s). Swings are 0.12 s long: too short to place a wheel on the next tread, so
the body is hopped up instead. 10 cm risers stop it after 3–4 steps on any tread; 20 cm treads
jam it on any riser (hind wheels meet a riser while a front wheel is still in swing — a state
the concentric 1–4-step training stairs never produce).

## 3. Reward audit: why the hop is the optimum of the current set

| term | weight | effect on stepping |
|---|---|---|
| `wheel_air_dwell` | −1.0 | full penalty for any wheel airborne > 0.05 s (grace 0.01 + ramp 0.04). Its 80 % stall relaxation needs projected speed < 0.10 m/s absolute; a robot climbing at 0.3–0.5 m/s never qualifies. Two sequential swings cost twice one simultaneous lift. **Main suppressor** (measured swing 0.12 s). |
| `wheel_stumble` | −0.5 | penalises the exact state `lift_limb_on_face` rewards (horizontal-dominant wheel force), with equal weight: the trigger nets ≈ 0, so the policy minimises face-contact time with one quick hop. |
| `lift_limb_on_face` | +0.5 | symmetric: square to a riser both front wheels trigger at once and the reward is maximised by lifting both (CTBC's rule is "larger face force lifts first, the other after it lands"). |
| `body_lift_when_stalled` | +0.25 | pays for base z-velocity while slow: rewards the hop itself. |
| `joint_pos_penalty` | −0.5 | largest penalty (−0.28/step); L2 deviation from the default pose, symmetric in time: a long swing with a high knee costs more than a short burst. |
| `action_rate`, `smoothness` | −0.08, −0.04 | per-step and symmetric; one burst is never dearer than two. Keep (they fight jerkiness). |
| `wheel_contact_cycles` | −0.005/touchdown | neutral between hop and walk (2 touchdowns either way), but taxes stepping as such. |
| `lin_vel_z`, `ang_vel_xy`, `soft_landing` | −2, −0.05, −0.002 | the only terms that favour alternation (a hop bounces, pitches and lands hard), but at −0.04 … −0.11/step they lose to the ones above. |
| `lateral_trot_sync` (GaitReward) | +0.5, Stage 3 only | the one term that can tell alternation from a hop; gated on \|vy\| > 0.15, so inactive on stairs. |
| nothing | — | no term distinguishes alternating from simultaneous lifts. |

Curriculum: with r = 8.6 cm the first ~10 of 20 levels (≤ 6 cm) are rollable, so the policy
practised "drive into the riser and let the wheel climb" for ~1000 iterations before stepping
was ever required; treads 30–40 cm only; the stairs speed cap (1.5 m/s) with a 90 %-of-commanded
displacement promotion means a robot that steps at 0.4 m/s cannot be promoted.

## 4. What the literature says (see research_notes/Alternating stair gait/)

- No paper names the "front pair together" hop, but simultaneous lifting is the known optimum of
  symmetric reward sets on discrete terrain (Advanced Robotics 2025; IsaacLab discussion #1977;
  Nat. Commun. 2024 Shafiee et al.: imposed couplings cut gap success to 13–48 %).
- The verified clock-free alternation term is the IsaacLab Spot `GaitReward` (diagonal sync ×
  same-side async on air/contact times, weight 10 vs tracking 5) — a verbatim port already
  exists at `go2_parity_rewards.py:1443`; it must be gated to stepping episodes or it taxes
  rolling (~0.04 while all wheels roll).
- CTBC (arXiv 2509.02986, wheeled biped): one-leg-at-a-time contact trigger; ablation 100/86/70 %
  at 8/20/22 cm with it, 62/2/0 % without; an annealed feed-forward lift template that the policy
  keeps after removal.
- Chamorro et al. ICRA 2024 (arXiv 2402.06143): velocity-only objectives did not produce step-ups;
  Ascento steps left-then-right; delay randomisation cut joint-velocity peaks 15 → 1.5 rad/s.
- Lee et al. Sci. Robotics 2024 (ANYmal-on-wheels): trots "like a point-foot quadruped" on stairs,
  rolls over bumps within a wheel radius; no gait reward in the final design.
- History length is not the blocker: Chamorro climbs stairs with no history, Go2-W with one past
  step, CTBC detects risers from 3 frames.
- No wheeled paper trained treads below 28 cm.

## 5. Proposed change set (Stage 2, no change to the actor or deploy.yaml)

1. `lift_limb_on_face` → one wheel at a time per pair (larger face force first; the other only
   after the first is back in contact), weight +1.0.
2. New `pair_double_lift` penalty: −1.0 × (1[FL & FR airborne > 0.03 s] + 1[RL & RR]). Zero on
   flat, zero for a trot.
3. `wheel_stumble`: only for wheels that are NOT lifting (sustained face contact without a lift),
   weight −0.3.
4. A "riser latch" (any wheel face contact in the last 0.5 s) used to relax, during stepping only:
   `wheel_air_dwell` (ramp 0.04 → 0.30 s and ×0.2), `joint_pos_penalty` (×0.4),
   `wheel_contact_cycles` (×0.2).
5. Stair-gated diagonal trot sync (`GaitReward` kernel) on the latch, weight +1.0; exactly zero
   while rolling.
6. Remove `body_lift_when_stalled`.
7. Terrain: risers 0.05–0.12 m (skip the rollable levels), treads 0.20–0.40 m.
8. Stairs column: promotion at 50 % of commanded displacement (per-column ratio), speed cap
   1.5 → 1.0 m/s.
9. Keep action_rate / smoothness; watch the estimator loss.

Risk to the dash: items 1–6 are all zero when all four wheels roll, by construction (latch or
airborne-pair gates); the only flat-ground effect is the removal of `body_lift_when_stalled`.
