# 224 — Objective 3 independent plan

Freeze m18v @4724 with the qualified Objective 2 rule or its qualified student. Rebaseline on paired seeds with the measured leg curve, flipped braking and sensor noise 1. The bare-m18v stance data guide probe selection.

## Stance targets

| Regime | Target and measurement |
|---|---|
| Straight at 1 m/s | Read actual hip-side angle relative to calibrated joint zero. Mirror signs for outward-positive reporting. Preserve the parent's per-leg absolute mean and p95 of absolute angle within 0.5°. |
| Straight at 3–5 m/s | Bring each leg's absolute mean to ≤1° with p95 ≤ parent +0.5°. Returning from the measured inward tuck may widen track toward 395 mm. Check lateral slip, axle track, hip current proxy and roll response before attributing savings to centering. |
| Straight at 7 m/s | Keep absolute means ≤1.5° and lower the largest per-leg p95 by ≥1°. Score swings and loaded stance separately. The bare parent's ~1° means coexist with ~5° excursions. |
| Launch and maneuvers | Use 4–10 s for steady qualification and command onset to 4 s for launch. On friction 0.4 log peak outward angle, track spread, lateral slip and time to 5 m/s. Reproduce splay on the frozen parent before testing an outward-only launch cap. Release steady steering for turning, sideways, reverse and braking. Preserve the roughly 12° yaw and 24° sideways hip freedom. |

Interpret “under the front” as near each front hip's fore–aft position in the trunk frame. Score median and tails of wheel-minus-hip x at touchdown and during loaded stance. If the parent is outside a provisional ±10 mm band, aim to reduce absolute median offset by ≥5 mm. Measure the correction from the hip. The brief's +216 to +250 mm is COM-relative. Also log wheels/contacts relative to full-system COM in the terrain plane, axle load share and contact duty.

Front placement changes pitch leverage and axle traction. A rearward front shift can consume same-side gap and forward support margin. A forward shift can increase force moment arms or unload the axle. At sprint speed an offset can change touchdown timing and stride, and suppressing hip excursions can remove useful lateral corrections. A front-shifted payload or grade can reverse an unloaded benefit. Measure slip, pitch, contact support and load share, especially when hip centering also changes track.

## Energy scoring

Extend the evaluator's physics-rate work accumulators. From delivered torque and joint velocity, report positive work, absorbed work and ∫τ²dt by hip, thigh, calf and wheel. Retain legacy absolute mechanical CoT.

Map joint torque/speed to motor shaft with ratio and direction-dependent efficiency. Estimate phase current as motor torque/Kt. Add I²R with consistent phase/RMS conventions, speed-dependent motor loss and driver loss to signed shaft power. Sum shared-bus draw and auxiliaries, then floor battery draw at zero for the no-charge case. Model local braking dumps before summing and bound battery regen by measured drive/BMS limits. Obtain Kt, winding resistance versus temperature, gearing, efficiencies and idle/loss data by actuator type. A measured torque–speed/DC-input-power map is preferable.

Without calibration, compare components at matched speeds and vary plausible loss/regen coefficients. Report break-even values if rankings flip. Confirm savings with paired battery-terminal ∫VI dt at matched speed, payload and battery state.

Score steady E/(mgd) using actual task progress and loaded mass. Compare standing-to-100 m joules and time at 0/20 ms. Freeze a mixed mission before search. Proposed segments are a 100 m dash, 50 m each at 1/3/5 m/s, a 20 m 15° climb, a 90° pivot, 5 m lateral and a stop. Fix load, starts and endpoints. Sum joules including turns and idle, and report each segment's time and energy.

## SSD, gates and transfer

| Stage | Plan |
|---|---|
| Box | Blend hip targets toward calibrated zero with gain 0–0.5. Shift front and rear wheel targets independently ±15 mm in trunk x using bounded local thigh/calf IK at fixed wheel height. Keep each nominal joint branch and fade out near singularities/limits. Use deploy offsets/scales, symmetric corrections and unchanged wheel actions. For forward motion, ramp with the policy's own speed estimate (settled engagement over 1–2 m/s). Screen a 0–1 sprint multiplier with a 5–6 m/s blend. A separate outward-only launch blend (0–0.5) can act while moving off on a straight forward command if the parent splays. Use command and yaw/lateral deadbands that preserve ordinary line-hold corrections. |
| Composition | Apply geometry to m18v's physical targets before the existing Objective 2 slew rule. The confirmed setting was 0.6 rad per 20 ms for front calves and 0.7 for all thighs. For a qualified student parent, bound modified targets by the same rates within the gate. Audit the action-history channel. Require exact parent replay at zero amplitudes and match the parent on identical observations when the gate is off. Check closed-loop transitions. Keep deploy kp, kd and actuator settings fixed. |
| Panel and noise | Pair seeds 0–2 on flat 1/3/5/7, 0/20 ms dashes, friction-0.4 launches at both delays, ±15° and +25° grades with starting heading errors, and 10 kg centered/front-offset payload. Repeat the front-offset low-grip case and steep climb at 20 ms for finalists. Add vx 3 + yaw 0.5, yaw 1, vy 0.5, a brake and straight-to-turn/reverse transitions. Score slope progress along the course and cross-track/heading error. Log gate activation and the geometry, energy and safety margins. Estimate noise from paired runs at identity and a small perturbation. |
| Search and confirm | Use 8 Morris trajectories at four levels on the relevant short cells. Retain effects above paired noise or interactions that affect a margin. Sample a local grid around the feasible region, include identity and both axes of strong interactions, fit a quadratic, and verify predictions with actual rollouts. Confirm one frozen candidate on ≥6 fresh pairs, then reuse the full Objective 2 A–H plus obstacle qualification. |
| Distil | Prefer one student trained on the composed teacher via the existing PPO plus on-policy imitation path. If an Objective 2 student already qualified, warm-start it and do one additional stage. Include parent labels for protected scenarios, label student rollouts, and retest both objectives after export. Target ≥80% retention of confirmed mission savings and require the same promotion gates. Use constrained reward fine-tuning only if probes show a gain that needs coordinated touchdown/traction changes outside this teacher's reach. Keep tracking and posture constraints and parent imitation on protected cells. |

**Promotion.** At each delay allow ≤0.05 m/s loss in dash peak, ≤1% loss in 40–100 m cruise and ≤0.10 s extra to 100 m. Allow steady tracking error to rise by at most 1% of commanded speed. Preserve maneuver tracking and slope progress within 2% of parent. Keep the Objective 2 dash/brake smoothness statistic within +0.02 rad. Require ≥3% lower mixed-mission energy and at most 1% higher steady CoT per band or 100 m energy at either delay. Use one-sided 95% paired bounds, with sample size set from the pilot. Require the straight geometry targets in the bands claimed.

**Hard vetoes.** No falls, new self/body contacts or lost parent qualification passes. Check each same-side 3D wheel-center minimum through launch and stride at physics rate against matched parent minima. Keep posture gates including the 4° flat launch dip ceiling and existing pitch, height and tuck limits. Require delivered torque within 95% of the signed DC envelope, including braking, and wheel targets within the agreed ~41 rad/s cap. Log requested torque and clipping as diagnostics. Preflight the parent's compliance. If it already breaches a hard limit, record the conflict before using it as a feasible reference.

**Stop.** If all reproducible energy winners breach the speed gates after local refinement, report “not achievable without losing speed” within the tested box and panel, with the closest Pareto points by delay. If the effect is below noise, the electrical ranking depends on calibration, or clearance is the binding constraint, report that specific result. A pose-only improvement can go to the lead separately with its measured energy trade-off.

## First probe

Use the saved vx 3 traces and posture audit to determine the direction toward the front hip line. At vx 3, two paired seeds × 0/5/15 mm front-only shift gives six short runs. Hold the other knobs at identity. Check realized loaded placement, absolute/positive work and torque-squared deltas alongside the gap and tracking margins. Advance only a point that moves the wheels as intended and gives a consistent energy signal. Check that point and the parent in paired 100 m runs at 20 ms before opening the full search.

Local references · [Agreed objectives](220_objectives_final.md) · [Baseline traces](obj3/stance_m18v.json) · [Posture audit](tools/posture_audit.py) · [Objective 2 confirmation](obj2/confirm_s_report.txt) · [SSD method](../high-speed-locomotion-for-wheeled-quadrupeds/plans/steer_search_distil_paper.md)
