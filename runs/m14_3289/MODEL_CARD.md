# m14 @3289 (1 Dec 2026)

One trained network, no wrapper. Copy student of m13 @2980 plus a rule teacher for full velocity-vector tracking
(sideways and yaw inside the gait, a carried frame below 3.2 m/s, the top command map: asked 6.0-6.5 is run as
6.0-7.0). 310 updates on the training machine, checkpoint 3289.

## Files
- `final.pt` TorchScript policy (360 inputs = 6 frames x 60, 16 outputs), md5 c077f037fb99c4718dad0034c2e2b608
- `final_weights.pt` training checkpoint (model_3289.pt), md5 eff2fe086fb37c8a5bfffdc37f56b1dc
- `deploy.yaml` deployment configuration (identical to m13's; gains and actuator values unchanged)
- `agent.yaml` training configuration of the run

## Measured (team evaluator, measured leg curve, flipped braking, sensor noise on; 36 seeds unless said)
| action delay | peak m/s | held m/s | 100 m s | self-contacts |
|---|---|---|---|---|
| 0 ms | 6.475 | 6.356 | 17.31 | 0 / 36 |
| 10 ms | 6.527 | 6.446 | 17.02 | 0 / 36 |
| 20 ms | 6.363 | 6.282 | 17.36 | 0 / 36 |
| 30 ms | 6.143 | 5.997 | 18.84 | 9 / 36 |

- Asked 6.5 m/s: 6.43 peak. Same-side wheel gap at 0 ms: 288.1 mm (worst seed). Launch dip 3.8 deg mean, 4.5 worst seed;
  sprint pitch -2.0 deg. Wheel speed maximum 41.2 rad/s.
- Obstacle group of the team battery (uneven 4 / 8 cm, 10 cm bars / blocks / step, mixed): 190 / 216 over 12 noise seeds.
- Pushes (250 N, 0.1 s) and delay / noise group: 96 / 102 on seeds 0-2 and 96 / 102 on seeds 3-5; every miss is "not
  recovered inside 4 s at top speed" except one self-contact in the 30 ms case; no push fall.
- 10 kg payload group (centred, +-7 cm, +14 cm, corner): 7 / 7.
- Vector tracking, command (vx, vy, wz) -> reached: (3, 0.5, 0) 3.06 / 0.50; (3, 1, 0) 3.00 / 0.71; (3, 0, 0.5) 2.86 / 0.51;
  (2, 0, 1) 1.89 / 0.92; (5, 0.5, 0) 4.54 / 0.29; (5, 0, 0.5) 4.15 / 0.43; (5, 0, 1) 3.53 / 0.79.

## Known limits
- 30 ms action delay: 9 of 36 dashes have a self-contact.
- One self-contact when turning on the spot with the payload (m13 had none).
- Sideways at 5 m/s reaches about 60 % of the command.
- Football-pitch model (plane + domes scaled to 10 / 20 / 35 mm under a 3 m straightedge; collab/FOOTBALL_FIELD_MODEL.md),
  100 m at command 6.5, 2 pitch layouts each, no falls or contacts in any run: mean speed over the 100 m at wheel
  friction 0.8 / 0.5 (dry grass) / 0.35 (damp) / 0.2 (wet): 10 mm 5.70 / 5.64 / 5.56 / 5.12; 20 mm 5.62 / 5.58 / 5.46 /
  5.01; 35 mm 5.43 / 5.41 / 5.29 / 4.82 m/s (held 5.7-6.3 m/s). On the bumps the wheel speed peaks at 42-46 rad/s.
- Wheel speed peaks at 41.2 rad/s (limit 40-41); the knee-share rule (<= 40 %) is not met.
