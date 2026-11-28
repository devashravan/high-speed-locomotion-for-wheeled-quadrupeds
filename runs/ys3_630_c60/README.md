# YS3 @630 (26 Nov 2026): W3B + turn in place by stepping

W3B @587, plus a new skill: for a pure-yaw command like (0, 0, ±1) the robot stays on its spot and turns by lifting and
placing its legs (a diagonal trot in place, about 2 steps per second per wheel), instead of skid-steering with all four
wheels on the ground. All other behaviour is copied from W3B.

How it was made: a scripted stepping teacher on top of W3B (trot in place, 60 mm lifts, legs swept around the turn
axis, stepping engaged only below 0.5 m/s) was distilled into W3B with BC + DAgger. The teacher's step clock is kept
in sync with the student's own gait. No PPO. One network, standard 360 -> 16 contract, no wrapper or hidden phase input.

Files
- `model_630_jit.pt`: TorchScript policy (the file to evaluate). md5 212f2375eccd5b9dc632a64e4d42a8ce
- `model_630.pt`: training checkpoint. md5 070d17eec007be2b243d911be72e548f
- `params/`: W3B's deploy.yaml (declared forward cap 6.0 m/s), env.yaml, agent.yaml. kp / kd and actuator values are
  unchanged.

Our numbers (judge-style evaluator, measured leg curve, sensor noise on, 2 seeds unless noted)
| | W3B @587 | YS3 @630 |
|---|---|---|
| (0,0,±1): yaw held | 70 % | 93-94 % |
| (0,0,±1): drift from the spot, last 6 s | 0.93 m | 0.03-0.06 m |
| (0,0,±0.5): yaw held / drift | 58 % / 1.0 m | 92 % / 0.15 m |
| (0,0,+1) friction 1.5: yaw held / max roll | 60 % / 10.1 deg | 89 % / 3.9 deg |
| wheels stepping >= 30 mm at ±1 | none | all four, ~1.2-2.2 per s |
| sideways scrub of loaded wheels at ±1 | 0.16 m/s | 0.12 m/s |
| (0,0,1) with 10 kg payload | falls 2/2 | 0 falls |
| 100 m dash, cap 6.0 (6 seeds) | 18.37 s | 18.36 s |
| launch nose dip | 6.5 deg | 6.5 deg |
| rear / front track at 6 m/s | 350 / 346 mm | 348 / 344 mm |
| obstacle wheel-centre minimum | 177 mm | 185 mm |
| battery /93, cap 6.0, 3 noise seeds | 75.0 (75 / 76 / 74) | 74.7 (76 / 72 / 76) |
| self-contact cases /54 | 2 | 4 |

Known gaps: at ±0.5 the inner rear wheel rarely steps; scrub is still above ChatGPT's 0.05-0.07 target; the paired
10-seed obstacle check was still running when this was packaged (half done: no significant difference to W3B).
