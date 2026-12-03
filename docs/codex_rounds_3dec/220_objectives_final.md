# 220 — Agreed objective list (Claude + Codex, rounds 218-219), for the team lead

No methodology decided yet; one objective at a time. Flat unloaded dash speed is a regression check throughout, and
every objective opens with a measured baseline on m17a @4415.

| Order | Objective | Team lead's items | Why grouped this way |
|---|---|---|---|
| 1 | Sim-to-sim agreement | 1 (sim-to-sim part) | Decides which simulator numbers we trust: training sim vs our evaluator vs xTerra's reported results. Every later gate depends on it. |
| 2 | Erratic movements | 3 | Cheap check of action / torque spikes, chatter and twitches at every command; fix only if something is found. |
| 3 | Stance geometry and efficiency | 0 + 2 | Hip side joint near 0 and wheels under the front of the body are one geometry question; xTerra links both to CoT. Settled before the robustness work so it does not have to be re-validated. CoT judged with a sim power proxy now, battery CoT on hardware later. |
| 4 | Sim-to-real robustness in simulation | 1 (sim-to-real part) + 7 | Literature sim-to-real techniques applied in sim (latency, actuator, sensor, randomisation ranges); latency drifting 0-20 ms within a run is the first concrete gate. On the settled gait. |
| 5 | Payload robustness and speed | 5 + 8 | Friction x 10 kg payload position randomisation, reverse (-1, 0, 0) with payload, dash speed with payload: one test panel. |
| 6 | High-friction yaw | 6 | Separate failure mode (turning grip, scrub, contacts) and test panel. |
| 7 | Terrain speed | 4 | Speed work last, on the settled gait and randomisation; includes the slope teacher result. |
| later | Hardware confirmation | 1, 2 | Tracking, contacts and battery CoT when hardware exists. |

Agreed caveats:
- "Hip at 0" applies to straight running (turns use up to 12 deg of hip side angle, sideways up to 24 deg).
- Any stance change keeps the same-side wheel gap, posture rules, the 95 % torque limit and the ~41 rad/s wheel cap.
- Item 1 needs a bounded paper list inside objectives 1 and 4 so it can close.

## Reorder, 4 Dec (team lead): organiser hardware change becomes objective 5
Organiser on Discord, 4 Dec 14:33: "There's a hardware change — vary your max wheel speed (actual, not no load)
between 33 rad/s and 35 rad/s"; incorporating it "should only take 500 iterations or so if done in the right way, just
decrease the max speed of the wheel per iteration by some amount". Team lead: finish the running drift-fix work
(objective 4), then this is objective 5; the rest shift down.

| Order | Objective |
|---|---|
| 1-4 | as above (1-3 closed; 4 = m22 @5342, drift-fix detector rule under test) |
| **5** | **Wheel speed limit 33-35 rad/s (actual, loaded)**: curriculum lowering the wheel limit over ~500 iterations; speed loss minimised, not budgeted |
| 6 | Payload robustness and speed (was 5) |
| 7 | High-friction yaw (was 6) |
| 8 | Terrain speed (was 7) |

Baseline fact (m22, existing 100 m dash traces, command 7): mean wheel speed while above 5.5 m/s is ~37 rad/s at
3 ms and ~36 rad/s at 20 ms, wheel peaks 42.5-43.3 rad/s; deploy.yaml wheel range +-45. So m22 runs its wheels above
the new limit for most of a dash. The ~41 rad/s cap in the caveat above is replaced by 33-35 rad/s.

### What "actual, not no load" means in the starter kit (README section 5 + dhav1w_constants.py)
The kit carries two wheel speeds:
- `WHEEL_NO_LOAD_SPEED = 45` rad/s: zero-torque intercept of the DC curve, `velocity_limit` in constants and
  deploy.yaml, the wheel action clip +-45. "Not reachable". **Unchanged** by the announcement.
- `WHEEL_MAX_SPEED = 40` rad/s: "the speed the wheel actually reaches" (README: rolling ceiling 40 x 0.086 = 3.44 m/s).
  **This is the number that becomes 33-35.** It is not in deploy.yaml. It enters the physics only through the wheel
  joint damping in `xmls/dhav1w.xml`, derived so that the motor torque left at that speed exactly cancels the passive
  losses: `damping = (14 x (1 - W / 45) - 0.2) / W` (frictionloss 0.2).

| W (actual max) | wheel joint damping | rolling ceiling W x 0.086 | passive loss torque at 37 rad/s |
|---|---|---|---|
| 40 (today) | 0.0339 | 3.44 m/s | 1.45 N.m |
| 35 | 0.0832 | 3.01 m/s | 3.28 N.m |
| 34 | 0.0948 | 2.92 m/s | 3.71 N.m |
| 33 | 0.1071 | 2.84 m/s | 4.16 N.m |

Checked: with the DC curve 14 x (1 - w / 45) and the kd 0.5 velocity loop at target 45, free spin settles exactly at W
for each damping value. So the change is: the wheel damping is 2.5-3.2x higher (randomised across 33-35, i.e. 0.083-0.107),
stall torque 14, no-load 45, kd 0.5 and the action clip stay. No deploy.yaml change needed (the team lead's no-gain-change rule holds).
Consequences: (1) wheel surplus torque reaches zero at 33-35 rad/s instead of 40; (2) when the legs carry the robot
faster than the wheels roll (m22 runs the wheels at ~37 mean, 43 peak), the wheels now brake with ~3-4 N.m each
instead of ~1.5; (3) the curriculum in the announcement = lower W (raise the damping) step by step over ~500
iterations, then randomise it per episode in 33-35. In mjlab this is a per-env `dof_damping` on the wheel joints
(model-field randomisation), with the evaluator copy given the same damping. Open question for the organiser: will the
official evaluator's XML carry the new damping, and one value or randomised per run?
