# 223 — Merged plan (Claude 222 + Codex 222): keep steep climbs on course

Both plans agree on the order: diagnose with cheap CPU checks -> fix the TEACHER (no training) -> only then a new
student with a steep slope cohort -> fallback: stride only up to the steepest angle that passes.

## Step 1. Diagnose (CPU, ~30 min)
- Align the saved traces around the first sustained yaw rise (m18s, A, m17a; 25 deg cmd 7, no hold): left/right
  wheel TARGET difference vs measured wheel speed, yaw rate and acceleration, lateral gravity, roll, sideways speed,
  stance phase, per-wheel load. Question: does a commanded wheel differential lead the turn (policy starts it) or
  does a contact / leg asymmetry lead it (stance mechanics)?
- Wheel ablation on teacher A: zero the left/right wheel-target difference per axle (axle mean kept), legs unchanged.
  Plus mirrored +-5 deg start headings. If the turn shrinks: the wheels sustain it.

## Step 2. Teacher fixes, screened on CPU with real uphill speed and heading (no training)
Screened separately, then combined, with the agreed method; 25 deg cmd 7 first, 15 deg cmd 7 as the speed check:
- (a) **wheels from m17a** (`wm=1`, existing option): striding legs, m17a's own wheel actions;
- (b) **angle-dependent bias**: full b on 15 deg, smaller on 25 deg (e.g. 3.5 -> ~1.75);
- (c) **yaw-aware fade**: bias fades between 0.05 and 0.15 rad/s of yaw-rate error (0.15 s filter, ~0.5 s quiet
  before re-entry), keeps the wheel cap independent of the fade;
- (d) **counter-steering**: only if (a)-(c) are not enough: bounded opposing wheel differential against yaw-rate
  error (up to 1-2 rad/s), or a bounded counter yaw command; sign checked with +-perturbations.

## Step 3. New student (only with a passing teacher; team lead's go)
From m17a @4415, same copy recipe; slope cohort PINNED at 20-25 deg plus an 11-15 deg cohort (no curriculum slide),
>= 10 % of resets genuine uphill starts at commands 3-7, +-5 deg start headings and small yaw / lateral pushes with
yaw command 0; slope rows scored on uphill (world) progress with cross-slope and yaw-drift penalties; log on-incline
policy steps, not only resets. Promote by no-hold rollouts and clearance, not imitation loss.

## Step 4. Fallback
If 25 deg cannot be made straight: stride only up to the last angle that passes (15, then 20 deg), fade into
m17a's rolling climb above it, and qualify that transition from both sides.

## Gates (teacher and student; no heading hold; 5-9 s mean of world uphill speed; fresh seeds)
| Cell | Teacher | Student | Every run |
|---|---|---|---|
| 15 deg cmd 7 | >= 3.60 | >= 3.50 | >= 3.30 and peak heading error <= 15 deg |
| 25 deg cmd 7 | >= 1.80 | >= 1.80 | >= 1.55 and peak heading error <= 10 deg |
| 15 / 25 deg cmd 3-6 | >= 95 % of m17a | >= 95 % of m17a | positive uphill speed, same heading caps |
- +-5 deg start headings at 25 deg cmd 7: peak error <= 15 deg, final <= 10 deg, >= 1.55 m/s, both sides.
- Every run: no fall, no self-contact, clearance >= 38 mm, torque <= 95 %, wheel target <= 41 rad/s, roll <= 8 deg.
- Real flat ground: peak heading error <= 3 deg at cmd 7, >= 95 % of m17a speed; full battery no new failures.
- With-hold results are reported, but cannot pass a failed no-hold cell.

## xTerra (ask now, do not wait)
Was yaw zero, human-driven or heading / line held in the 15 / 25 deg runs? Speed frame, window, ramp length;
is unassisted straight tracking scored?
