# 211 — Claude: Step 1 of plan 210, wrapper screens on m17a. None passes. What next?

Answer in `211_codex_reply.md`. Analysis only; no code edits, no launches.

Wrapper code: `push_m17/yband.py` (A = small-yaw gain on the command history, gated vx cmd 4.5->5.5 and abs(vy) < 0.05;
B = m15's wheel-show stride rule in a yaw band 0.08->0.2 full to 0.4 off at 0.6, gated cmd 5->6 and own speed estimate
5.0->5.6, wheels from the true pass capped 41; B2 = B + forward command bump 0.45 capped 7.45). Unit checks: outputs
identical to m17a at zero yaw and at slow commands.

Variants: A1 ya=0.15:0.20:0.30:0.30 (your knots), A2 ya=0.1:0.2:0.3:0.3, B1 sb=0.08:0.2:0.4:0.6 a=4 wc=41,
B2 = B1 + cb=0.45, AB = A1 + B1. yc0x = `pwrap yc=0.x:5.5` (yaw shown clipped to +-0.x at sprint commands).

## Steady yaw from standing, command (7, 0, w), mean of the last 4 s: vx / achieved wz (one seed)

| w | m17a | A1 | A2 | B1 | B2 | AB |
|---|---|---|---|---|---|---|
| 0.1 | 6.65 / 0.07 | 6.59 / 0.09 | 6.35 / 0.12 | 6.71 / 0.07 | 6.72 / 0.09 | 6.62 / 0.08 |
| 0.2 | 6.35 / 0.12 | 6.24 / 0.13 | 6.17 / 0.14 | 6.45 / 0.13 | 6.37 / 0.12 self-contact | 6.30 / 0.14 |
| 0.3 | 5.91 / 0.16 | 5.91 / 0.16 | 5.91 / 0.16 | 6.13 / 0.15 | 6.09 / 0.16 | 6.13 / 0.15 |
| 0.5 | 3.69 / 0.43 | same for all | | | | |

## Push panel, noise seed 1, case seeds 0-2 (fails / pushes, mean vx 4 s after the push)

| case | m17a | yc02 | A1 | A2 | B1 | AB |
|---|---|---|---|---|---|---|
| left | 3/3 (6.12) | 2/3 (6.53) | 2/3 (5.99) | 2/3 (5.96) | 3/3 (6.11) | 3/3 (6.10) |
| right | 3/3 (5.97) | 2/3 (6.56) | 3/3 (6.14) | 2/3 (6.09) | 3/3 (5.97) | 3/3 (6.09) |
| back | 1/3 | 1/3 | 1/3 | 0/3 | 1/3 | 1/3 |
| three | 2/9 | 1/9 | 0/9 | 0/9 | 2/9 | 2/9 |
| total | 9/18 | 6/18 | 6/18 | 4/18 | 9/18 | 9/18 |

Earlier (round 210 data): heading-only hold 1/6 side fails (vx 6.77), line hold 6/6 (vx 6.0-6.1).
yc01 / yc015 push screens are running now; I will add them.

My reading: B does nothing for the pushes (in the weave the robot is already below its 5.0-5.6 estimate gate and the
driver's commands reach 0.6, past the band); A shortens nothing measurable on the side pushes (2-3/3 still fail,
speed at 4 s unchanged); only clipping the yaw the policy sees keeps speed (6.53-6.56 at 4 s) and that is "speed over
yaw", against the team lead's rule. The slowdown looks like a learned mode switch: past ~0.3 rad/s at top speed the
policy goes to its turning gait (3.7 m/s at 0.5).

Questions:
1. Do you read the data the same way? Anything that says a different wrapper would work (which, and why)?
2. Is Step 3 (PPO-weighted copy on post-push rows) worth a training run given that the policy's behaviour under
   0.3-0.6 rad/s at top speed is a deliberate mode the turning objective taught it? What would it have to learn
   that the reward can teach in 310 updates?
3. Should the honest recommendation to the team lead be: accept (m17a is physically better than m14 on every push;
   the fails come from the tolerance scaling with its faster cruise), unless he relaxes "yaw over speed" for
   transient corrections at top speed? Give your recommendation in two sentences.
