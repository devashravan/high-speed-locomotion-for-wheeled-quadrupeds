# Derating-safe sprint at commands 6.5 and 7 (Claude draft + Codex 261, 5 Dec). Awaiting the team lead's go.

## Merged plan after Codex 261 (collab/261_codex_reply.md) — this section supersedes the draft below where they differ

Corrections to my draft (Codex, checked):
- The 33.9-35.3 % whole-dash knee figure (rt_rules.py) uses APPLIED torque, which is 0 when the knee is past no-load;
  the 54-59 % steady figure uses substep REQUESTED torque. Window AND measure differ; it is not only launch dilution.
  W34 0 ms cmd 7 RL calf: applied 43.5 %, requested 82 %, substep-request duty 58.5 %.
- The clamped `_m2_knee` loses severity above 15 rad/s; time spent above still costs. PPO has no simulator gradient.
  Strong flat-row imitation of a bad trajectory can override any penalty, so the cost is one suspect, not proven cause.
- Feasibility (saved W34 0 ms dash, RL, last 4 s): 16 extensions of 1.20-1.28 rad in 113.5-123 ms; minimum at
  12.16 rad/s = 98-105 ms. Fits on paper only with a flat velocity profile (a half-cosine needs ~160 ms). So: retime /
  flatten the swing first; change excursion / touchdown timing only if that fails. No footfall-order change needed yet.

Gates (both commands 6.5 and 7, steady window AND whole dash, physics-step, per joint, never pooled L/R):
1. Knee speed: zero samples above no-load in either direction (hard development target); report peak, time beyond,
   strides affected; optimise from 0.8-0.9 x no-load.
2. Duty: < 35 % at >= 95 % of the signed limit on BOTH the applied and the requested measure; 30 % = design margin;
   no +0.3 knee waiver; count nonzero requests against zero capacity separately.
3. Exposure: longest stretch at >= 98.5 % <= 100 ms (provisional) plus total time above 98.5 %; worst rolling 100 ms /
   1 s / 4 s RMS torque and integral of torque^2 no higher than m36b; seek a REDUCTION on the front thighs.
4. Travel / stability: 0 stop hits, 0 self-contacts, 0 falls; knee >= 0.05 rad from both stops (provisional); wheel
   gap per seed >= parent; no load just moved onto wheels or front thighs.
5. Speed: paired mean steady speed and peak >= m36b, 20 m and 100 m no longer, worst seed published.

Steps:
0. One trace, both measures x both windows (2 x 2 table) to reconcile the duty numbers.
1. Swing diagnosis at W34, commands 5.25 / 5.5 / 5.75 / 6 / 6.5 / 7, same seeds and delay draw: anchor to lift-off
   and to the first crossing of 0.8 / 1.0 x no-load; knee P and D parts, request, bounds, delivered torque and power,
   thigh motion, contact force; knee work BEFORE the crossing -> commanded (active) vs coupled whip vs momentum;
   find the last phase where braking still has torque. Both rear knees and both front knees, 0 ms and drift.
2. Teacher screen on m36b actions (no training): identity (must reproduce m36b) / earlier flatter rear-knee return /
   retimed or softer rear-thigh swing / both; small Morris screen then local refinement at W34, 0 ms, fixed 20 ms and
   0-20 ms drift. Stop rule: after one screen + one refinement with no passing teacher, move to swing-geometry changes
   or the PPO arm. A near-miss teacher is never distilled.
3. Training (only after the go), at most 300 updates per arm from m36b @6997, four matched arms: continuation /
   new rear-knee extension cost only (onset below no-load, quadratic + linear tail, scaled by per-env no-load) /
   passing teacher only / both. Checks every 100 updates; stop on hard failure or two checks with no exposure gain.
   Fallback arm: plain PPO with flat-sprint copying released.
4. Qualification: >= 36 paired seeds per W 33 / 34 / 35, command and delay; held-out W and delay sequences, command
   transitions, brake / restart, payload, pushes, yaw, slopes, rough, 108-run blocks sentinel. kp / kd / actuator
   values never changed. Declared max stays 7.0 during development; if only 6.5 passes, the lead decides.
5. xTerra questions (team lead sends): the exact derating / DQ signal (units, threshold, averaging window, hysteresis);
   does passive overspeed count; braking authority above base speed; which position limit cuts kp; continuous and
   transient ratings vs speed; thermal time constants, start temperature and run / rest schedule; whether 65 / 75 change
   delivered torque; a replay of our final export on their telemetry if possible.

---
(Original Claude draft follows.)

Goal (team lead, 5 Dec): a model that can be run at full stick (declared max 6.5 or 7.0) with no risk of motor
derating, because a derated motor on test day means disqualification. No hardware steps; everything closes in sim.

## What derating is, as far as anyone has told us
- Organiser on Discord (30 Nov): derating comes from SUSTAINED peak torque, not brief periodic peaks.
- Review meet: "saturating the motors is allowed"; "do not rely on peak torque".
- Judge on Discord: a joint at its position limit gets its kp cut until it is back in range.
- xTerra configs: motor temperature warn 65 / fault 75. Engineer (5 Dec): "magnetic saturation".
- Not published: continuous torque rating, thermal thresholds of the DHAV-Hy drives, the exact disqualification rule.
So "safe" here means: short stretches at the limit, low time at the limit, low RMS torque (heat), no joint driven outside
its speed range, and no joint riding its position stop.

## What the m36b @6997 plots show (Desktop torque_study, steady last 4 s, flat, W 34, measured legs, mirrored braking)
| | 6.5 @ 0 ms | 7.0 @ 0 ms | 7.0 @ 0-20 ms drift |
|---|---|---|---|
| body speed | 6.19 | 6.22 | 5.78-5.91 |
| rear knee max speed (no-load 12.16 rad/s) | 21.6 | 21.4-22.6 | 22.5-24.9 |
| rear knee time >= 95 % of limit | 57 % | 58-59 % | 54-57 % |
| front thigh time >= 95 % / longest stretch / RMS | 26-27 % / 58 ms / 28.8 N m | 23-27 % / 54 ms / 28.5 | 31-33 % / 92-97 ms / 28.7 |
| front knee time >= 95 % | 22-23 % | 22-23 % | 26-29 % |
| rear thigh time >= 95 % | 8 % | 6 % | 7-9 % |
| rear wheel time >= 95 % (speed-limited) | about 21-28 % at every command | | |

- The rear knee is the problem: in every swing it EXTENDS at 18-25 rad/s, up to twice its no-load speed, where the
  motor has no torque (mirrored braking curve). At 0 ms it is just as bad, so it is the gait, not the delay.
- The team's "whole 100 m dash" duty number (knee 33.9-35.3 %) hides it, because the launch dilutes the average. In the
  steady sprint the knee is at its limit 54-59 % of the time.
- Threshold (commands 5.0-6.0 sweep): the knee stays inside its speed range up to command 5.25 (body 4.75-4.96 m/s) and
  overspeeds from 5.5 (body 5.06-5.11). No command of m36b gives both >= 5 m/s and a safe knee.
- Cause in training (collab/obj5/m34src/env_m34.py): `_m2_knee` costs extension above 11 rad/s with width 2 and a clamp
  at 2, so the cost is flat above 15 rad/s and gives no gradient between 15 and 25 rad/s. Flexion has the m30 hinge at
  no-load and it works (flexion peaks at about -11.5 rad/s). The front knee has the m34 extension hinge at 0.8 v_nl.
  The rear knee's extension has only the saturated `_m2_knee`.
- Headroom: the rear thighs are at their limit 6-11 % of the time (m22 study: rear thighs ~unused in the push).

## "Derating-safe" gates (all at commands 6.5 AND 7.0)
Measured in the steady sprint window AND over the whole dash, at 0 / 10 / 20 ms and 0-20 ms drift, W 33 / 34 / 35,
36 seeds per cell, physics-step logs.
1. No overspeed: every knee and thigh |speed| <= its no-load speed (knee 12.16 rad/s); share above 0.95 x no-load < 1 %.
2. Duty: every joint (wheels too) at >= 95 % of its limit < 35 % of the time (team lead's rule), steady window too.
   Proposed margin target 30 %.
3. No long stretch: longest unbroken time at >= 98.5 % of the limit <= 100 ms for every joint.
4. Heat proxy: per-joint RMS torque <= m36b's (front thigh 28.8 N m).
5. No position-stop riding: every knee > 0.05 rad from both stops in the sprint.
6. Speed: no loss against m36b paired (peak, 20 m, 100 m) at 6.5 and 7 (no-speed-margin rule). If the gates cannot be
   met without a loss, report the smallest loss and let the team lead decide.
7. Everything else no worse: falls 0, self-contacts 0, same-side wheel gap >= parent per seed, sentinel cells of the
   speed-push plan (slopes, uneven 4 cm, blocks 5 / 10 cm, pushes, 10 kg payload, yaw).

## Steps
0. Diagnose one rear swing (sim only, laptop or Mars, physics-step log of m36b at 7.0, 0 ms):
   - is the 20+ rad/s extension commanded (knee target running ahead) or passive (thigh swing whips the shank and wheel
     while the knee target holds)?
   - what the knee PD requests vs what the curve allows across the swing; thigh speed / acceleration at the same time;
   - when the extension can still be braked (speed < ~0.8 v_nl, where the curve still gives torque).
   Output: the timing window and which joint has to change.
1. Teacher rule on m36b actions (no training), screened on 12 seeds then 36:
   - rear-knee swing relief: start resisting extension before ~0.8 v_nl (knee target held back / earlier braking in
     the swing phase), strength and phase as parameters;
   - if step 0 says passive whip: soften the rear-thigh forward swing at the same phase, and move work into the rear
     thigh's stance push (phase lead) to keep speed;
   - Morris screen, then a local response surface, on the 2-4 parameters, at commands 6.5 / 7 with 0 and 20 ms.
   - Stop rule: if no setting meets gates 1-2 with speed loss < 0.1 m/s, go to step 2 with the best one and say so.
2. Training (only after the go): resume m36b @6997, at most 300 updates plus a matched m36b continuation control:
   - fix the rear-knee extension cost: onset 0.8 x v_nl, no saturation (or clamp far above 25 rad/s), all commands;
   - distil the passing teacher on flat sprint rows, rt3r25 on rough rows as in m36b;
   - log knee overspeed share and steady-window duty every 100 updates; keep the last passing export.
3. Qualification at 6.5 and 7: gates 1-7, held-out W 31 / 32 / 36, drifting delay, kp x0.8 / 1.2, torque x0.9,
   vx -1..7 sweep, pushes, 10 kg payload. Then choose deploy.yaml lin_vel_x max (7.0 if it passes, else 6.5).
4. Ask xTerra (in parallel, team lead sends): continuous torque rating, drive temperature derate / cut-out, what counts
   as "derated" for disqualification, what a drive does when a joint is driven past its no-load speed.
