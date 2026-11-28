# YS3 @620 (26 Nov 2026): W3B + turn in place by stepping

W3B @587, plus a new skill: for a pure-yaw command like (0, 0, ±1) the robot stays on its spot and turns by lifting and
placing its legs (a diagonal trot in place, about 2 steps per second per wheel), instead of skid-steering with all four
wheels on the ground. All other behaviour is copied from W3B.

How it was made: a scripted stepping teacher on top of W3B (trot in place, 60 mm lifts, legs swept around the turn
axis, stepping engaged only below 0.5 m/s) was distilled into W3B with BC + DAgger. The teacher's step clock is kept
in sync with the student's own gait. No PPO. One network, standard 360 -> 16 contract, no wrapper or hidden phase input.

Files
- `model_620_jit.pt`: TorchScript policy (the file to evaluate). md5 fbb3e0a278f045fd0f59a6f9076d2281
- `model_620.pt`: training checkpoint. md5 9bb2e8dc4f516b493542e6d022fb473e
- `params/`: W3B's deploy.yaml, env.yaml, agent.yaml. Declared forward cap 6.0 m/s in `ys3_620_c60`, 6.5 m/s in
  `ys3_620_c65`. Nothing else differs; kp / kd and actuator values are unchanged.

Our numbers (judge-style evaluator, measured leg curve, sensor noise on; turning cases 2 seeds)
| | W3B @587 | YS3 @620 |
|---|---|---|
| (0,0,±1): yaw held | 70 % | 94-95 % |
| (0,0,±1): drift from the spot, last 6 s | 0.93 m | 0.06-0.07 m |
| (0,0,±0.5): yaw held / drift | 58 % / 1.0 m | 93 % / 0.03-0.06 m |
| (0,0,+1) friction 1.5: yaw held / max roll | 60 % / 10.1 deg | 90 % / 4.1 deg |
| wheels stepping >= 30 mm at ±1 | none | all four, ~1-2.2 per s |
| sideways scrub of loaded wheels at ±1 | 0.16 m/s | 0.12 m/s |
| (0,0,1) with 10 kg payload | falls 2/2 | 0 falls |
| 100 m dash, cap 6.0 (6 seeds) | 18.37 s | 18.35 s |
| launch nose dip | 6.5 deg | 6.3 deg |
| rear / front track at 6 m/s | 350 / 346 mm | 349 / 343 mm |
| flat wheel gap, official dash (two settle lengths) | 274 / 273 mm | 270 / 272 mm |
| flat wheel gap, mean of 10 noisy dashes | 265 / 265 mm | 266 / 263 mm |
| obstacle wheel-centre minimum | 177 mm | 182.5 mm |
| battery /93, cap 6.0, 3 noise seeds | 75.0 (75 / 76 / 74) | 74.7 (75 / 75 / 74) |
| self-contact cases /54 | 2 | 0 |
| obstacles, 10 noise seeds paired: bad outcomes /180 | 8 | 9 (McNemar p 1.0) |
| 100 m dash, cap 6.5 (1 seed, local) | 18.05 s | 18.05 s |

Transitions (all 0 falls, 0 self-contacts): turn start / stop, reversal, turn -> drive -> turn, 3 m/s drive -> turn,
friction 0.25 and 0.5, 0.3 rad/s.

Known gaps:
- At ±0.5 rad/s the inner rear wheel rarely steps.
- Scrub is still above ChatGPT's 0.05-0.07 target.
- step_10cm fails 3 / 30 obstacle runs (W3B 0 / 30).
- The flat wheel gap is 1-4 mm narrower than W3B's in the official dashes, within run-to-run noise.
