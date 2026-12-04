# Real robot stable at 5 m/s+ — merged plan (Claude 260 draft + Codex 260), 4 Dec ~23:10. Awaiting the team lead's go.

Why: the xTerra POC said any team whose policy runs the REAL DHAV-Hy stably at 5 m/s+ gets a direct intern. We have no
robot; xTerra deploys our exported policy (deploy.yaml and gains fixed, 50 Hz, blind, 6-frame history). So the work is:
prove in simulation, with margins, that one exported policy is stable at 5-5.5 m/s across every real-world error we can
name, then hand xTerra a package + note that earns a supervised trial. Sources: `collab/260_claude_plan_hw5.md`,
`collab/260_codex_reply.md`. Numbers marked E are proposed engineering thresholds (estimates), to be replaced by
xTerra's measurements when they come.

## Starting point (facts)
- m36b @6997: sim peak 6.28-6.49 at W 33-35, 0 falls / self-contacts in the 12-36 seed batteries; at 7 m/s the knee is
  at >= 95 % torque ~35 % of the dash, flight 11-15 %, peak vertical force 2.3 body weights.
- Known weak spot: actuator delay that DRIFTS 0-20 ms (held ~100 ms) -> same-side wheel touches (m36b 13 / 21 / 22 of 36
  at W 33 / 34 / 35, at command 7). Training on drift failed (m22b / m23 / m23b); the detector rule dr85 cut scripted
  jump touches 56 -> 16 of 90 on m22 (false triggers never checked).
- m20b sweep (objective 4): torque x0.8-1.1, kd x0.8-1.2, encoder bias x2 broke nothing; stale sensors 20 ms and
  per-step jitter hurt rough cells only. These are high-command results on older models: all must be redone on m36b
  at the chosen operating point.

## Steps
0. **Questions to xTerra (the team lead sends; answers narrow every range).** Their 5 m/s test: scored interval, how
   speed is measured, surface, lane width, run-out, start and stop procedure, command sequence (step or ramp), load.
   Hardware: measured end-to-end latency and its jitter, wheel and leg torque / speed curves at operating voltage and
   temperature, continuous (thermal) limits, wheel braking authority, IMU model and filtering, safety trips (joint speed
   / torque). Interface: joint order / signs / zero pose / scales, history start-up and reset, last-action semantics,
   whether a command governor (slew limit) can run in their command path. Ask for one timestamped low-speed log if they
   have one.
1. **Operating-point map of m36b (exact JIT + YAML)**: flat, W 33 / 34 / 35, commands 5.0-6.0 in 0.25 steps, rising and
   falling (look for gait switches / hysteresis), 0 and 20 ms, 12 paired seeds. Per command: speed (E gate: mean >= 5.2
   m/s over the middle 50 m, every 10 m split >= 5.0, lane error <= 0.5 m), launch and stop separately, per-joint motor
   duty (rt_rules), torque vs a derated envelope (x0.8), joint-speed p99, flight %, contact forces, pitch, same-side gap
   at every physics step (gap_audit), smoothness, xTerra rubric items. Pick the LOWEST command that passes with the most
   reserve (expected 5.5).
2. **Robustness sweep at that command** (sweep4 / zero5 cells adapted to the exact command profile; 12 paired seeds,
   then 36 fresh on the limiting cells; raw traces kept): one factor at a time, then physically likely pairs (weak
   battery + asymmetric grip at launch; stale IMU + delay rise at braking).
   - Delay: fixed 0-20 ms (30 / 40 as stress), per-tick jitter, drifting tau 100 / 500 ms, the scripted 3 -> 20 ms jump
     vs sham across a stride (cruise and braking), stale sensors.
   - Actuators: leg torque x0.8-1.1, no-load speed x0.85 (voltage sag), kp / kd x0.8-1.2 (evaluator only).
   - Sensors: noise x2, encoder bias x2, IMU mount +-2 deg.
   - Ground / body: friction 0.4 / 0.7 / 1.0 and a left-right 0.4 / 1.0 split, mass +-15 % with consistent inertia,
     COM +-2 cm, the organiser's 10 kg payload case (safety only).
   - Recovery: 250 N 0.1 s side push, turns, operator release, commanded stop, uneven ground.
   For each failing factor: last pass / first fail, refined; that threshold is the margin.
3. **New physics the evaluator lacks (Codex C), added to an evaluator COPY only if step 2 leaves margin to test them**:
   (a) battery-bus sag + thermal current limit (no-load speed falls with total electrical demand; torque limit with a
   leaky integral of current^2; hot starts); (b) filtered IMU tilt (complementary filter on simulated specific force:
   false pitch under acceleration, delayed separately from joints); (c) gear backlash 0-1 deg + 0-10 ms torque rise
   between PD demand and applied torque; (d) flush strips of unequal friction under one wheel pair.
4. **Fix only what breaks inside plausible ranges, cheapest first**: (a) command ramp / slew limit if launch or stop is
   the risk (needs state: a small wrapper that keeps the last limited command, with immediate stop priority; only if
   xTerra can run it, else bake the ramp into the policy); (b) dr85-style detector rule for drifting delay, after
   checking lead time, missed rises and false triggers on m36b at the operating point; (c) only if no command passes:
   fine-tune m36b for the 5-5.5 band on the failing conditions (m36 recipe, parent anchored on other rows, equal-budget
   continuation as control). Freeze the first export that passes every in-envelope gate on held-out seeds.
5. **Gates for the hardware candidate** (exact export, every run; E unless noted):
   | quantity | gate |
   |---|---|
   | falls / self-contact / body strike / lane exit / missed stop | 0 anywhere in the envelope |
   | speed | step-1 gate in every nominal cell; 10 m splits >= 5.0 under the perturbations |
   | torque | per joint < 10 % of cruise at >= 95 % of the derated envelope; launch and stop pass at 0.8x authority |
   | joint speed | cruise p99 <= 85 % of the derated limit, peak below the hard trip (xTerra's value) |
   | delay | all fixed / jitter / drift 0-20 ms cases and the scripted jump; 30 / 40 ms reported |
   | wheel gap | same-side axle-centre >= 220 mm at EVERY physics step, launch to rest; other unintended pairs >= 15 mm |
   | pitch | flat: <= 5 deg at cruise p99, <= 10 deg peak through launch / push / braking |
   | rubric | posture, no tuck / splay, smooth joints, no nosedive, no onset jerk (xTerra review meet) |
   Note: 0 failures in 36 runs still means up to ~8 % failure rate at 95 % confidence per cell; report it that way.
6. **Hand-off to xTerra**: export + hash, tested command profile, validated ranges, first failing condition outside
   them, worst-case trace / video, and the hardware assumptions still unverified (motor heat, braking authority,
   timing). Suggest staged speeds (3 -> 4 -> 5 -> 5.5) with their stop criteria.

## Order and cost
Steps 0-1 first (step 1 is evaluation only, ~1 h on Mars). Step 2 ~2-3 h on Mars. Step 3 only if needed (evaluator
work, ~1 day). Step 4 depends on what breaks. No training before the team lead's go.
