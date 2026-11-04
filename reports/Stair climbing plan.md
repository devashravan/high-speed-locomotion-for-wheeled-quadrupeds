# Plan: climb stairs by stepping, never by pushing and drifting

Goal: on 8–11 cm stairs the robot climbs; when a riser stops it, it lifts legs
and steps over, instead of pushing on the riser, turning away and driving off.
Any stepping pattern is fine; what must go is "push, drift, give up".

## Why it pushes and drifts today (from the analysis)

1. Pushing is free, lifting is taxed. A wheel pressed into a riser earns
   `lift_limb_on_face` (+0.5) and pays `wheel_stumble` (−0.5): net zero. A wheel in
   the air pays `wheel_air_dwell` (−1) after 0.05 s and `joint_pos_penalty` (−0.5,
   the biggest penalty) the whole time. Shortest lift wins → 0.12 s double hop.
2. Turning away is cheap. Tracking is in the body frame: once the robot has yawed,
   driving forward tracks `vx` again and `directional_progress` follows the new
   heading. Only `track_ang_vel_z` is paid, briefly, during the turn. Stuck →
   yaw → drive is the best policy under these rewards.
3. Nothing pays for going UP. No term rewards gaining terrain height.
4. The curriculum taught pushing first: ~10 of 20 stair levels (≤ 6 cm) are rollable
   with an 8.6 cm wheel, so the policy practised "drive into the riser" for ~1000
   iterations before stepping was ever needed. Treads 30–40 cm only.
5. The stairs column cannot be promoted at the top: promotion needs 90 % of the
   commanded displacement at up to 1.5 m/s; a robot stepping at 0.4 m/s is demoted.

## Changes (new Stage 3 of the Phase3 task; actor, obs, deploy.yaml unchanged)

### A. Make the riser a trigger (per wheel, training-only)
- `riser_latch[w]` = 1 when wheel w has a horizontal-dominant contact force (> 10 N,
  horizontal > vertical); stays 1 for 0.5 s after the last such contact or until the
  wheel lands on ground higher than where it was flagged. Cheap, computed once per
  step, shared by every term below. Zero on flat ground, slopes, bumps.
- One-at-a-time rule per pair (front FL/FR, rear RL/RR): the flagged wheel with the
  larger face force is "eligible"; its partner becomes eligible only after it has
  landed. (CTBC, arXiv 2509.02986: 86 % vs 2 % at 20 cm with/without this rule.)

### B. Rewards that pay for a real attempt and charge pushing
| term | weight | rule |
|---|---|---|
| `riser_lift` (replaces `lift_limb_on_face`) | +1.0 | eligible wheel airborne: +1 per step for up to 0.4 s of swing, +0.5 × upward limb velocity |
| `riser_push` (replaces `wheel_stumble`) | −1.0 | flagged wheel still in face contact and NOT lifting for > 0.3 s: sustained pushing |
| `pair_double_lift` | −1.0 | both wheels of a pair airborne > 0.03 s |
| `terrain_rise` | +3.0 per 10 cm | increase of the GROUND height under the base (base z − `base_clearance`), gated on any latch; hop-proof (a hop changes clearance, not ground height); zero on slopes (no latch) |
| `heading_hold` | −0.5 per rad | for straight commands (\|wz_cmd\| < 0.1): \|yaw − yaw at last command resample\|, so turning away from a riser costs as long as the heading is wrong — what the driver does on the dash |
| `body_lift_when_stalled` | removed | rewarded the hop |

### C. Relax, only while a latch is set
- `wheel_air_dwell`: ramp 0.04 → 0.30 s and ×0.2 (a 0.3 s swing becomes affordable)
- `joint_pos_penalty` ×0.4, `wheel_contact_cycles` ×0.2
- `lin_vel_z`, `action_rate`, `smoothness`: unchanged (they fight the hop and the jerk)

### D. Terrain and curriculum
- Stair risers 0.05 → 0.12 m by level (skip the rollable levels), treads drawn from
  0.20–0.40 m per tile, same concentric hills (they worked).
- Stairs column: promotion at 50 % of the commanded displacement (per-column ratio
  in `terrain_levels_tracking`), speed cap 1.5 → 1.0 m/s.
- Everything else (flat, rough, slopes, obstacles, pushes, payload) unchanged.

### E. Training schedule
- Resume `model_5800` at 2048 envs, Stage 3, 1500 iterations (~3 h at 2048 envs).
- Checkpoints every 100 as before; TorchScript next to each.

## Decision gates (the obstacle course + the stair grid, both already scripted)

| when | pass if | else |
|---|---|---|
| iteration ~6300 | `riser_lift` > `riser_push` in TensorBoard and `pair_double_lift` falling; stair grid: 10 cm / 35 cm ≥ 6 steps | check `heading_hold` is not fighting pushes; raise `riser_push` to −2 |
| iteration ~6800 | obstacle course: 3 × 10 cm steps passed with and without 10 kg; speed cap ≥ 3.5; flat falls ≤ 0.12 | Plan B |
| iteration ~7300 | 10 cm / 20 cm treads ≥ 6 steps; no "stuck here" in the course | Plan B |

Plan B (if lifting still does not appear by ~6800): CTBC's annealed feed-forward
lift — during training, add an open-loop lift trajectory `0.5·(1 − cos 2πt/0.6 s)`
on hip/knee of the eligible wheel for 0.6 s after its trigger, scaled by k_ff that
decays 1 → 0 over 500 iterations. The policy keeps the gait after k_ff = 0
(their result). Train-time only: the deployed network is unchanged.
Plan C: a stair-flight terrain (straight 6–12-step flights) in place of the hills,
if 20 cm treads still jam.

## What this does NOT touch
- The actor, its 360-d input, the 16 outputs, deploy.yaml, the TorchScript export.
- Flat-ground behaviour: every stair term is zero with all four wheels rolling; the
  only flat-ground change is `heading_hold`, which helps the dash.
