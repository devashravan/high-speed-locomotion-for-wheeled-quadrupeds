# Evaluation results of final.pt (m38a @7595)

`m38a/` holds the results of the submitted policy (m38a @7595, under the organiser's wheel limit; see
`m38a/README.md`). `m38/` holds those of the submission until 5 Dec night (m38 @7296), `m36b/` those of the submission
before it (m36b @6997). `m17a/` holds those of the submission until 4 Dec (m17a @4415). `m14/` holds those of the
submission before that (m14 @3289), kept
for comparison; the table below describes the m14 folders. `reproduction/` holds the fresh-clone re-runs of stages
52 and 53.

`m17a/`: `tracking_table/` (same command as below), `dash_100m/` (36 noise seeds, 0-30 ms delay, posture and motor
use), `obstacles_pushes_payload/` (groups E with 6 noise seeds, C, D, G with 3), `commands_slopes_payload/` (the
command list on flat, 15 / 25 degree slopes and with payload; command switches), `field_grounds/` (100 m at
command 7 on 25 sports and field grounds, 3 seeds, with the parent m16g for comparison).

## m14 folders

All runs use xTerra's MuJoCo driver with the measured leg torque-speed curve, braking limited by the same curve, and
sensor noise on unless the file says otherwise. These are the results behind `submission/MODEL_CARD.md`.

| folder | what |
|---|---|
| `tracking_table/` | `scripts/eval_policy_dhav1w.py`, flat, 8 s per command: tracking error, CoT, height per command (`runs.csv`, `summary.csv`, figures) |
| `dash_100m/` | 100 m from standing at the 7 m/s command, 36 noise seeds at 0 / 10 / 20 / 30 ms action delay: peak, held speed, time, wheel distance, launch dip, pitch, motor-limit use; speed bands and launch profiles |
| `obstacles_pushes_payload/` | obstacle group (uneven 4 / 8 cm, 10 cm blocks / bars / step, mixed), push group (250 N, 0.1 s; standing, half speed, top speed, turning, braking, three in a row) and sim-to-real group (delay, noise, encoder bias, kp / kd x0.8 / 1.2, torque x0.8), per noise seed |
| `commands_slopes_payload/` | every command of the declared range on flat, 15 and 25 degree slopes and with a 10 kg off-centre payload; combined (vx, vy, wz) commands and command switches |
| `friction/` | wheel spacing and falls at wheel friction 0.2 / 0.4 / 0.8 / 1.0 (stand, walk, dash, turn) |
| `torque_study/` | per joint: torque against speed with the motor limit, share of time near the limit, at commands 5 / 6.5 / 7 |
| `football_pitch/` | 100 m at command 6.5 on a football-pitch model (bump grades 10 / 20 / 35 mm, friction 0.2-0.8); `MODEL.md` = the model and its sources |
