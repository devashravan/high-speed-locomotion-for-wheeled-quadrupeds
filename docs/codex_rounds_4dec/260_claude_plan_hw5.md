# 260 — Claude's draft: "stable at 5 m/s+ on the REAL robot" (4 Dec ~22:50)

Goal (xTerra POC via the team lead): any team whose policy runs the real DHAV-Hy stably at 5 m/s+ gets a direct intern.
We have no robot: xTerra deploys our exported policy (deploy.yaml fixed, kp 40 / kd 1, 50 Hz, fixed observation list).
So "stable on hardware" = robust in simulation across every real-world error we can name, with margin, at 5-5.5 m/s,
plus the xTerra deployability rubric (posture, no tuck / splay, no near-touching wheels, smooth joints, no nosedive at
acceleration, no sudden motion at command onset, low contact forces when not needed, follows commands, no drift at 0).

## What we already know (facts)
- m36b @6997 (current best): sim peak 6.37-6.49, 100 m 17.5-17.9 s at W 33-35; 0 falls / self-contacts in the 12-36
  seed batteries; knee at >= 95 % torque ~35 % of a 7 m/s dash (binding); hind wheels 25 %.
- Objective-4 sweep (on m20b, one factor at a time, 12 seeds): torque x0.8 / 0.9 / 1.1, kd x0.8 / 1.2, encoder bias x2
  broke nothing; kp x1.2 failed 12/12 (gains fixed by rule, but real PD may differ); per-step delay jitter 0-20 ms fine;
  stale sensors 20 ms hurt blocks only; **delay that drifts 0-20 ms (held ~100 ms) -> same-side wheel touches**
  (m36b: 13 / 21 / 22 of 36 at W 33 / 34 / 35). Training on drift did not fix it (m22b, m23, m23b); a detector rule
  (obj4/detrule.py, dr85) cut scripted-jump touches 56 -> 16 of 90; its false-trigger check was never finished.
- xTerra's sim test (30 Nov): flat + 15 / 25 deg, commands 1..7 one by one (peak per command), reverse, lateral,
  yaw, 2 pushes, 10 kg with whole-robot COM shift; safety = falls, self-contact, smallest body clearance.
- At 7 m/s the gait flies 11-15 %, peak vertical force 2.3 body weights, knee at its limit in the swing reversal.
  5 m/s needs far less: the point of a "hardware mode" is MARGIN, not speed.

## Unknowns of the real robot (to be covered by ranges; ask xTerra for real values first)
actuator latency and its jitter / drift; real torque-speed curve and battery-voltage sag (lower no-load speed);
thermal derating ("peak torque not holdable": front thigh only 21 % holdable, Discord 30 Nov); PD tracking (real kp / kd
effect, motor friction, backlash); IMU noise / bias / gyro filtering; joint encoder offsets; wheel radius / tyre grip /
floor friction; mass, COM and inertia errors; foot / ground compliance; the start procedure (from stand? command step or
ramp?); E-stop / safety limits on joint speed or torque.

## Steps
0. **Questions to xTerra (team lead sends):** test protocol for the 5 m/s run (track, start, command profile, how
   "stable" is judged), measured latency, motor torque / speed limits incl. voltage sag and derating, IMU model / filter,
   floor surface, safety cut-offs, whether they log runs. Answers narrow every range below.
1. **Baseline audit of m36b at commands 5 / 5.5 / 6 (W 33-35, 0 / 20 ms, 36 seeds)**: speed, launch, motor duty
   per joint (rt_rules), peak torque vs a derated envelope (x0.8 / 0.7), joint-speed margins, flight %, contact-force
   peaks, pitch / height / dip, same-side wheel gap, action rate and joint acceleration (smoothness), braking 5 -> 0,
   pushes, plus every xTerra rubric item. Hypothesis: at 5.5 m/s all margins are much larger than at 7.
2. **Robustness sweep at command 5.5** (existing obj4/sweep4.py, one factor at a time, 12 seeds, cells dash / push /
   brake / turn / 15 deg / payload-COM): delay fixed 0-40 ms, jitter, drift (tau 100 / 500); sensor noise x2, IMU bias,
   encoder offsets; leg torque x0.6-1.1 and no-load speed x0.8-1.0 (battery sag); kp / kd x0.8-1.2 (evaluator only);
   friction 0.4-1.0; mass +-15 %, COM shift; wheel radius +-3 %. Output: the failure threshold of each factor = the
   margin. Report it as a table for xTerra.
3. **Fix only what breaks inside plausible ranges**, cheapest first: (a) a command governor / acceleration ramp
   (stateless wrapper) if launch or 7 m/s behaviour is the risk; (b) the dr85 detector rule for drifting delay, after its
   false-trigger check; (c) distil into one student from m36b only if a wrapper is not enough (m36 recipe, flat rows).
   No new broad randomisation (Xie / Tan / xTerra: it costs nominal performance).
4. **"Hardware mode" checkpoint**: m36b (or the fixed student) with a recommended command (5.5) and, if needed, a cap.
   Gates: zero falls / self-contacts / missed finishes over the whole sweep grid inside the agreed ranges at 5.5;
   peak >= 5.0 m/s held in every cell; motor duty well under the rule; rubric items clean; 36 paired seeds.
5. **Deliverable for xTerra**: package + one-page note (validated ranges, recommended command, known limits, what
   to watch), and a viewer / video of the 5.5 m/s dash under the worst plausible conditions.

## Open questions for Codex
- Is m36b at a lower command the right base, or should a dedicated 5.5 m/s policy be trained (less flight, wider
  stance, more margin)?
- Which real-world factors are most likely to break a blind wheeled-legged policy at 5 m/s that our sweep misses?
- How to judge "stable on hardware" from simulation with no hardware data (which margins, which thresholds)?
