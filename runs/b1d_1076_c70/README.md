# b1d @1076 (27 Nov 2026): our best checkpoint so far (Objective B pick)

Base a1e_919 (Objective A pick), fine-tuned with PPO for fixed action delays of 0 / 10 / 20 / 30 ms, with the first
leg-leg contact ending the episode and a hold on the no-delay behaviour. One network, standard 360 -> 16 contract, no
wrapper.

Files
- `model_1076_jit.pt`: TorchScript policy (the file to evaluate). md5 69298ac646d9a51bf814b4abcccc768b
- `model_1076.pt`: training checkpoint. md5 ea3c10cb53f93c60f75157233331f39a
- `params/`: deploy.yaml (declared forward limit 7.0 m/s), env.yaml, agent.yaml. kp / kd and actuator values are
  unchanged.

Our numbers (team evaluator `eval_scenario_dhav1w.py`, measured leg curve, sensor noise on, heading hold "line")
| | b1d @1076 |
|---|---|
| flat 100 m, max command 7.0, no delay: peak vx | 6.146 mean, 6.135 lowest seed (12 seeds) |
| same: held speed / 100 m time | 6.06 m/s / 17.70 s |
| 30 ms action delay, flat: self-contact | 0 of 12 runs (parent a1e_919: 6 of 6) |
| battery /93, 3 noise seeds | 86 / 85 / 87 |
| battery groups | C (10 kg payload, flat) 7/7, D (pushes) 23/23, G 11/11, H (stacked) 3/9 |
| flat same-side wheel-centre minimum | 256 mm |

Known gaps (measured 27 Nov)
- 10 kg payload on rough ground, full command, 3 seeds per position: bars 10 cm 7 of 27 clean, uneven 6 cm 17 of 27.
  Front-heavy positions (front-centre, both front corners) fail every time on bars.
- Action delay on rough ground with no payload: bars 10 cm clean 3/3 at 0 ms, 0/3 at 10 ms and 20 ms; uneven 6 cm
  3/3, 2/3, 0/3.
- Mid-speed tracking: command 4.5 m/s gives 4.21, command 5.0 gives 4.65.
- Obstacle wheel-centre minimum 179.9 mm (parent a1e_919: 182.5 mm).
- Peak is 0.004 m/s under our 6.15 target at the 7.0 limit. With the declared limit at 7.5 (nothing else changed) the
  peak was 6.171 mean / 6.157 lowest over 6 seeds, but the battery has not been run at 7.5.
