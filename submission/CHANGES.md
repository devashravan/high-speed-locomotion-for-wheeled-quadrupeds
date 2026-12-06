# Changes from m36b @6997 (deploy W 35) to Tiger @7496

`submission/final.pt` is Tiger @7496. It is m36b @6997, run with a 35 rad/s wheel cap ("m36bw35"), trained for
another 500 PPO updates. Those updates targeted one weakness: a payload at a corner or to one side, combined with a
side push. Everything else was held to m36b.

The code is the task `xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-Tiger`
(`xterra_loco/mjlab/tasks/velocity/config/dhav1w/phase4_tiger_env_cfg.py`), the launcher
`scripts/rl_ownfast/tiger_train.sh`, and a copy-loss option in `xterra_loco/mjlab/rl/joint_bc_m22.py`. The plan and the
smoke test are in `plans/rl_ownfast/50_tiger.md`.

---

## 1. The problem in m36bw35

These are the speed ladder's `corner10` runs: 10 kg at (+7, +7, +14) cm from the trunk centre, three 250 N side pushes
of 0.1 s, `deploy_w35.yaml`. Before any push, m36bw35 leaned toward the loaded side, about 3° standing and 8–10° at
3–7 m/s commands, and its yaw rate wobbled. A push toward the load then rolled it over. It fell at -1, 0, 3 and 7 m/s.

The cause was in m36b's own training. It already had 10 kg corner cases and 250 N side pushes, but the copy loss held
every loaded row to the parent policy (weight λ = 1000), so PPO never changed the loaded behaviour.

## 2. What changed in training

**Starting point:** a full resume of `runs/m36b_6997/model_6997.pt`, with the actor, critic and estimator weights
continued, the copy loss anchored to m36b itself, and the counter at 6997.

**Route:** the repository's own fine-tuning route for m36b, the Phase4-W33 task (plans 41 and 42), kept as it is:
- wheel free-spin limit at the 33–35 rad/s endpoint, 15 % of robots on the old plant as a hedge;
- LR 1e-5 fixed;
- 10-update critic warm-up;
- action delays of 0 / 10 / 15 / 20 ms;
- a drifting delay on 20 % of robots;
- no broad copy cut above 3 m/s.

| # | Change | Setting | Why |
|---|---|---|---|
| 1 | More side and corner loads | Case event on 45 % of resets (was 30 %), at 10, 12.5 or 15 kg. Corner cases counted twice and side cases added, so about 70 % of loaded robots carry the weight off to one side. | m36b saw too few side-loaded episodes to learn from them. |
| 2 | Pushes aimed at the load | Same 250 N, 0.1 s lateral push. On side-loaded robots (≥ 5 kg, COM y offset ≥ 2 cm), half the pushes are aimed at the loaded side (±35°). Loaded robots are pushed 1/0.6 as often. | The push toward the load is the one that rolled m36b over. |
| 3 | Level under load (`tg_level`, weight -2) | Roll beyond 2° (in units of 4°, squared) plus 0.5 × roll rate squared. Scaled from 0 at 3 kg to 1 at 10 kg; applies at every speed. | Removes the standing lean toward the load. |
| 4 | No yaw wobble under load (`tg_yaw`, weight -0.5) | Yaw-rate error on straight commands, with the same load scaling. | The yaw wobble came before each roll-over. |
| 5 | Copy loss loosened where the fix happens | Copy weight × 0.1 on side-loaded robots and on loaded robots up to 2 s after a push (`XT_TG_BCW`, `joint_bc_m22.py`). Every other row keeps the full m36b copy: unloaded running, centre loads including 20 kg, the launch. | Lets PPO change the loaded behaviour while holding m36b's speed and gait everywhere else. |

Run: 500 updates (6997 → 7496), 4096 envs, 48 steps per env, seed 42, on one desktop GPU. Command:

```bash
ITERS=500 NUM_ENVS=4096 bash scripts/rl_ownfast/tiger_train.sh tiger cuda:0
```

Checkpoints 7100, 7200, 7300, 7400 and 7496 were screened. 7496, the last one, is the best on every count below.

## 3. The deploy contract: wheel cap 35 rad/s

`submission/deploy.yaml` is m36b's deploy contract with the wheel limit set to 35 rad/s, the "W 35" deployment that
m36b was screened and chosen under. It changes 12 values:
- the clip on each of the four wheel velocity actions: ±45 → ±35 rad/s;
- the four wheel entries of `actuator.velocity_limit`: 45 → 35.

Everything else is unchanged:
- joint order;
- action scales: hip 0.125, thigh and calf 0.25, wheel 5.0;
- PD gains: legs kp 40 / kd 1, wheels kd 0.5;
- effort limits;
- observation layout: 360 dims, 6 frames, term-major;
- command range: vx -1 to 7 m/s, vy ±0.5 m/s, ωz ±1 rad/s.

The policy never commands a wheel above 35 rad/s.

## 4. Results against m36bw35

All results use the team evaluator, the measured actuator curve and `deploy_w35` for both models.

### Robustness battery (150 runs)

| | m36bw35 | **Tiger @7496** |
|---|---|---|
| Runs passed | 143 / 150 | **147 / 150** |
| Falls | 2 | **1** |
| Pushes not recovered | 3 | **0** |
| Payload group (10 / 15 / 20 kg at the centre, ±7 cm in x and y, +14 cm in z, corner) | 21 / 21 | 21 / 21 |
| Push group (250 N, standing to top speed, front / side / back / three in a row) | 20 / 23 | **23 / 23** |
| Actuator group (delay 10 / 20 / 30 ms, kp / kd ±20 %, torque 0.8, sensor noise) | 10 / 11 (30 ms: self-contact) | **11 / 11** |
| Rubble with 10 kg | fell | no fall, but a self-contact (still a fail) |
| 10° plateau with 20 kg | fell | fell (unchanged) |
| Mixed rough terrain | self-contact | self-contact (unchanged) |

The groups not listed scored the same for both models:
- dashes 4/4;
- commands 11/11;
- rough terrain 17/18;
- friction 10/10;
- standing 6/6;
- ground types 13/14;
- slopes 11/12;
- ridges 5/5;
- ice 5/5;
- braking 6/6;
- endurance 4/4.

**Roll peak with the payload** (lower is better):

| Load | m36bw35 | Tiger @7496 |
|---|---|---|
| 10 kg corner | 14.7° | 13.8° |
| 15 kg corner | 17.3° | 16.3° |
| 20 kg corner | 24.6° | 22.3° |
| 20 kg at +7 cm y | 15.7° | 14.5° |

### Speed ladder (44 runs, every integer command -1 to 7 m/s)

| | m36bw35 | **Tiger @7496** |
|---|---|---|
| Passed | 40 / 44 | **42 / 44** |
| `corner10` (10 kg corner + three 250 N pushes) | falls at -1, 0, 3, 7 m/s | **falls at -1, 0 m/s only** |
| Roll at `corner10`, 3 m/s / 7 m/s | 70° (fall) / 70° (fall) | **29° / 38°** |
| flat, 20 kg, 6 cm uneven, sideways | all pass | all pass |

### Speed

| | m36bw35 | Tiger @7496 |
|---|---|---|
| Flat 100 m from standing | 18.31 s | **18.25 s** |
| Held speed, flat 100 m | 6.20 m/s | 6.18 m/s |
| Time to 5 m/s | 3.54 s | **3.50 s** |
| 25 field grounds, total 100 m time | 542.1 s (25 / 25) | **538.2 s (25 / 25)** |
| Battery uneven dashes, held speed | 3.93 m/s | **4.09 m/s** |
| 6 cm uneven at a 6 / 7 m/s command, held | 3.99 / 3.70 m/s | 3.65 / 3.34 m/s |

### Motor and posture checks

These show no change; the two models are equal here:

| | m36bw35 | Tiger @7496 |
|---|---|---|
| Level launches (< 2.5 cm, < 3°) | 3 / 34, worst drop 12.6 cm | 3 / 34, worst drop 11.6 cm |
| Runs past a joint stop | 44 / 69, worst 0.19 rad | 43 / 69, worst 0.19 rad |
| Knee above 12.17 rad/s | 26 % | 26 % |
| Thigh heat (45 % continuous rating, 30 s) | 1.21 | 1.22 |
| Wheel speed mean / time above 35 rad/s | 29.8 rad/s / 2 % | 29.8 rad/s / 2 % |

## 5. What is not fixed

- **10 kg corner load with pushes, standing still or reversing at 1 m/s:** it still rolls over (ladder `corner10` at
  0 and -1 m/s).
- **10° plateau with 20 kg:** it falls, the same as m36bw35.
- **30 ms action delay:** it now passes the battery run. Over three seeds on football ground, one of three runs still
  has a brief self-contact (m36bw35: two of three). Both models roll about 18–24° at this delay. Delay above 20 ms is
  outside the training range.
- **Launch dip, joint stops, rear-knee speed and thigh heat:** unchanged from m36bw35; Tiger did not target them.
- **Corner lean is only 1–2° smaller.** The copy loss still holds most rows to m36b, by design, to keep its speed.
- **Known gap in the route:** the Phase4-W33 task has m36b's base task and copy loss, but not every term m36b was
  trained with in its own pipeline: knee flexion, wheel-gap floors, front-knee extension, the W-relative wheel bound and
  the teacher rows of its last stages. Tiger was trained without them for 500 updates. The results above are measured
  on the final policy, so they include any effect of that.
