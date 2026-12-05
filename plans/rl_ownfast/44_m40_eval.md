# m40 @7100: evaluation (5 Dec 2026)

- **Checkpoint:** `runs/m40_7100/final.pt` (TorchScript, md5 f0763a96…). Its `deploy.yaml` is identical to m36b's.
- **Batteries:** the same ones and the same conditions as d1b @199, m36b @6997 and e1 @7196 (measured leg curve, flip
  braking law, 33-35 rad/s wheel where stated).
- **Server results:** `analysis/limits/m40_7100`, `analysis/{sim2real,gate,grass2,gate_ms,slopebat}/m40_7100`.

## Verdict

m40 is an MoE-line policy like m36b / e1:
- **Safest under load:** random-robot loaded falls 1 / 62; grass self-contacts 1 / 96, the cleanest of all.
- **Slower than d1b** whenever there is delay: 100 m at 15-20 ms on the wheel plants is 1.0-1.5 s slower.
- **The worst mid-speed tracker so far:** rms 0.42, undershooting by 0.3-0.7 m/s at commands 3-6.5.
- **Stands 3° nose-down:** its launch peak is only +0.5° above that stance.

## Speed

### 100 m on the 33-35 wheel (2 seeds): t100 s, F fall, S self-contact
| policy | D33 0ms | D33 15ms | D33 20ms | D35 0ms | D35 15ms | D35 20ms | N33 0ms | N33 15ms | N33 20ms | N35 0ms | N35 15ms | N35 20ms | 30 ms (D33/N35) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m40 @7100 | 18.3 | 18.7 | 19.4 | 17.8 | 18.3 | 19.0 | 18.0 | 18.4 | 19.1 | 17.6 | 18.1 | 18.6 | 22.0S / 20.1 |
| d1b @199 | 18.1 | 17.7 | 17.9 | 17.5 | 17.1 | 17.3 | 17.7 | 17.3 | 17.4 | 17.2 | 16.9 | 17.0 | 18.4S / 17.2S |
| m36b @6997 | 18.0 | 18.5 | 19.2 | 17.6 | 18.2 | 18.9 | 17.7 | 18.3 | 18.9 | 17.4 | 17.8 | 18.5 | 21.8S / 20.6 |
| e1 @7196 | 18.0 | 18.4 | 19.1 | 17.5 | 18.1 | 18.7 | 17.8 | 18.2 | 18.8 | 17.3 | 17.7 | 18.3 | 20.6 / 19.8 |


**Command 7 on the nominal wheel (gate):**
- 0 ms: held 6.26 m/s, 100 m in 17.42 s (d1b about 6.48 / 16.84).
- 20 ms: held 5.92 m/s, 100 m in 18.08 s (d1b 6.56 / 16.53).

## Robustness, payload, random robots

```
ckpt      | t100 0/10/15/20ms   cont0-20 | 25/30ms cont | pl@0 2.5-12.5 mean  pl@20 mean  plFall | stops fall | MC unl held/mean100/fall/cont | MC ld fall/cont/held | launch nose-down max / h-drop
m40_7100  | 17.95 / 17.93 / 18.39 / 18.99   0 |  2 | 22.09  21.95  0 | 4 | 4.94/4.46/1/20 | 1/14/4.69 | 0.5 / 4.1cm
d1b_199   | 17.67 / 17.28 / 17.28 / 17.44   0 |  6 | 19.69  19.22  0 | 0 | 5.33/4.95/1/15 | 12/23/5.18 | -
m36b_6997 | 17.66 / 17.75 / 18.18 / 18.87   0 |  1 | 21.83  21.82  0 | 4 | 4.95/4.56/0/15 | 2/11/4.75 | -
e1_7196   | 17.64 / 17.80 / 18.08 / 18.70   0 |  0 | 21.66  21.22  0 | 5 | 4.99/4.59/0/8 | 1/7/4.76 | 0.5 / 3.8cm
```

- **Random robots:**
  - unloaded: held 4.94 m/s (= m36b), d1b 5.33;
  - loaded falls: 1 (d1b 12, m36b 2, e1 1).
- **Payload dashes 2.5-12.5 kg:** mean 22.1 s, no falls. It slows down when loaded, as m36b does; d1b takes 19.7 s.
- **Stops:** 4 falls, all in the out-of-range 7 → −2 case at 0 ms. m36b does the same.

### Gate (flip law, nominal wheel)
| policy | dash | gain | mid | launch | slope | lat | obst | push | payload | stand | mid_rms_0 | mid_rms_20 | stand_leg_rms | stand_creep_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m40 @7100 | 24/24 | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 19/21 (fell 0, self 0) | 8/8 | 16/18 (fell 0, self 2) | 17/17 | 11/17 (fell 6, self 0) | 2/2 | 0.416 | 0.394 | 0.090 | 0.373 |
| d1b @199 | 24/24 | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 11/18 (fell 2, self 5) | 17/17 | 13/17 (fell 4, self 0) | 2/2 |  |  |  | 0.482 |
| m36b @6997 | 21/24 (fell 0, self 3) | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 17/21 (fell 2, self 0) | 8/8 | 16/18 (fell 0, self 2) | 17/17 | 10/17 (fell 7, self 0) | 2/2 |  |  |  | 0.360 |
| e1 @7196 | 24/24 | 4/5 (fell 1, self 1) | 28/28 | 15/16 (fell 0, self 1) | 19/21 (fell 0, self 0) | 8/8 | 17/18 (fell 0, self 1) | 17/17 | 10/17 (fell 7, self 1) | 2/2 |  |  |  | 0.359 |

### Grass (96 runs at 15/20 ms) and multi-seed
- **m40 @7100**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 1, body-contact runs 0
  - mid rms over seeds: 0 ms 0.428 (n 21)  15 ms 0.409 (n 21)  20 ms 0.398 (n 21)  30 ms 0.372 (n 21)
  - kp1.2_lat30: 0/5 (fell 0, contact 5)  lat40: 0/5 (fell 0, contact 5)  obst: 21/36 (fell 0, contact 15)  payload: 54/85 (fell 31, contact 1)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **d1b @199**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 17, body-contact runs 0
  - kp1.2_lat30: 0/5 (fell 2, contact 5)  lat40: 2/5 (fell 0, contact 3)  obst: 15/36 (fell 1, contact 21)  payload: 63/85 (fell 22, contact 16)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **m36b @6997**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 6, body-contact runs 0
  - kp1.2_lat30: 0/5 (fell 0, contact 5)  lat40: 3/5 (fell 0, contact 2)  obst: 23/36 (fell 0, contact 13)  payload: 52/85 (fell 33, contact 2)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)
- **e1 @7196**: grass TOTAL clean-done 96/96, falls 0, self-contact runs 15, body-contact runs 0
  - kp1.2_lat30: 0/5 (fell 0, contact 5)  lat40: 5/5 (fell 0, contact 0)  obst: 23/36 (fell 3, contact 13)  payload: 52/85 (fell 33, contact 2)  slope25_10kg: 5/5 (fell 0, contact 0)  slope30_10kg: 0/5 (fell 0, contact 0)

## One-factor sweeps (2 seeds × D33 / N35)

| Factor | m40 | d1b | m36b |
|---|---|---|---|
| kp ×0.6 / ×0.7 / ×0.8, 0 ms | 33.9 / 24.7 / 20.7 | 25.8 / 22.6 / 20.3 | 33.6 / 24.8 / 20.4 |
| kd ×0.5 / ×0.7, 20 ms | 25.6 (4 contacts, 4 trunk) / 21.6 (3) | 20.3 (1) / 18.3 | 24.6, 1 fall / 22.3 (3) |
| Sag ×0.9 / ×0.7, 20 ms | 20.1 / 24.7, clean | 19.2 / 3 falls | 19.9 / 24.3 |
| Sensor delay 10 / 20 ms on top of 20 ms | 21.1 (2) / 23.0 (4) | 17.8 (3) / 20.0 (4) | 21.1 (1) / 22.4 (1) |
| Soft ground at 20 ms | clean (1 trunk at 0.1) | contacts in every run | contacts |
| Push 450 N at 7 m/s | clean, 23.4 | 1 contact, 21.1 | 1 fall |
| Uneven 6 / 8 / 12 cm at command 7 | 18.0 / 21.4 / **3 falls** | 13.3 / 15.4 / 1 fall | 15.4 / 19.6 / 1 fall |
| Step 10 / 15 cm | 0 / 3 falls | 2 / 4 | 0 / 3 |
| Slope 20° / 25° at command 4 | 13.2 / 15.4 (no falls) | 15.5 / 18.9 (1 fall) | 13.0 / 15.2 (1 fall) |
| Turn at 7 m/s, yaw 0.5 | 3.25 m/s | 5.78 | 3.27 |
| Random commands at 20 ms | 4.84 / 4.24 m/s | 5.17 / 5.22 | 4.93 / 4.49 |

## Launch (0 / 20 ms, D33 + N35, 2 seeds)

| | m40 | d1b @199 |
|---|---|---|
| Standing pitch | 3.05° nose-down | 0.06° |
| Peak above stand | +0.49° / +0.53° (absolute about 3.5°) | +3.16° / +2.87° |
| Crouch | 4.1 / 7.4 cm | 3.8 / 3.9 cm |
| Time to 4 m/s | 2.07 / 1.82 s | 1.71 / 1.48 s |

m40 doesn't dip because it already stands nose-down. Its peak absolute pitch is about the same as d1b's. It accelerates
0.3-0.35 s slower to 4 m/s, and at 20 ms it crouches 7 cm.
