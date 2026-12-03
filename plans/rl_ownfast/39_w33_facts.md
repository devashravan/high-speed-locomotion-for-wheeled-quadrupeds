# 39: facts for the next stages on m22 (3 Dec 2026)

## Owner's request

Plan the next stages on m22 @5342 so that it is robust on sim-to-real in different cases.
- The robot clearly degrades as wheel damping rises.
- **New hardware limit (organisers, 3 Dec):** the wheel's actual top speed is 33 rad/s instead of 40.
  - The judge's words: "vary your max wheel speed (actual, not no load) between 33 and 35 rad/s".
  - The judge said about 500 iterations should do it, lowering the max wheel speed a little each iteration.
- **Process:** Claude and Codex plan separately, criticise each other, agree, then continue.

## Code

- m22's own training code (m18v → m20b → m22) is being pushed to the own-fast / final-submission branch by the owner. Those branches currently end at m17a.
- rl_ownfast already has the m-line classes: EstimatorMLPModel (mirror) and TrackBCPPO. These are the copy loss and teacher labels used for m14-m17a.
- **m22 checkpoint:** `runs/m22_5342_in/m22_5342/model_5342.pt`.
  - actor: MLP and estimator (324 → 256 → 128 → 3);
  - optimizer, estimator optimizer, curriculum and terrain state.
- **Wheel model in the constants** (`dhav1w_constants.py`): no-load speed 45 rad/s, saturation torque 14 N·m, friction loss 0.2. The joint damping is derived so that the free spin equals WHEEL_MAX_SPEED: 0.0339 at 40 rad/s.
  - The team's 33 rad/s change sets WHEEL_MAX_SPEED to 33, giving damping 0.10707 (×3.16).
  - 35 rad/s gives 0.0832 (×2.45).
- **Alternative model, a "weaker motor":** keep the damping at 0.0339 and lower the wheel no-load speed to 36.4 rad/s (33 free spin) or 38.9 rad/s (35 free spin). The evaluator option is `--wheel-speed-scale` 0.8096 / 0.8632.
- **mjlab DR available:** `dr.joint_damping`, `dr.joint_friction`, `dr.joint_armature`, `dr.pd_gains`, `dr.effort_limits`.
- **Deploy contract:** actor obs and action layout fixed, wheel action clip ±45, 50 Hz. An organiser-confirmed WHEEL_MAX_SPEED is a characterisation change.

## Measurements

All runs use the flip law, measured curve and noise. Plan 38 has the full tables.

### Current plants (m22 / m15 / r14d)

| | m22 | m15 | r14d |
|---|---|---|---|
| 100 m at 0 / 15 / 20 ms | **16.54** / 16.80 / 17.41 | 16.90 / 16.87 / 17.28 | 16.86 / **16.36 / 16.43** |
| 10 kg corner stop falls | 29/30 | 30/30 | 20/30 |
| loaded turn at 4 m/s falls | 7/20 | 6/20 | 0/20 |
| grass wheel-contact runs of 96 | **4** | 18 | 45 |
| obstacles (multi-seed) | **23/36** | 21/36 | 15/36 |
| mid rms at 20 ms | 0.44 | 0.37 | 0.04 |

### Mismatch sweep: 100 m [s], 0 / 20 ms

| | m22 | r14d |
|---|---|---|
| wheel damping ×2 | 19.4 / 18.7 | 17.6 / 16.9 |
| wheel damping ×3 | **30.3 / 26.0** | 18.6 / 17.9 |
| no-load −20 % (all joints) | 25.4 / 22.0 | 19.7 / 19.9 |
| sensor delay 10 ms, plus 20 ms actuator | 19.6 | 16.7 |

### New wheel plants: 100 m [s], 0 / 15 / 20 ms (2 seeds)

| plant | m22 | m15 | r14d |
|---|---|---|---|
| D33 (damping ×3.16) | 31.5 / 27.8 / 26.8 | 32.6 / 31.1 / 30.2 | **18.8 / 18.0 / 18.2** |
| D35 (damping ×2.45) | 24.0 / 22.5 / 23.0 | 23.6 / 22.6 / 24.2 | **18.0 / 17.2 / 17.3** |
| N33 (no-load 36.4) | 24.5 / 20.6 / 19.9 | 24.1 / 20.3 / 20.1 | **18.3 / 17.5 / 17.6** |
| N35 (no-load 38.9) | 19.1 / 18.1 / 18.4 | 18.8 / 18.1 / 18.4 | **17.7 / 16.9 / 17.0** |

On the new plants:
- **Payload:** 10 kg corner stop at 5 m/s and 10 kg turn at 4 m/s, wz 1. m22 falls 2/2 on every plant; r14d falls 1/2.
- **Obstacles:** uneven 8 cm at cmd 7, all plants. m22 takes 45 s or ends with a contact; r14d takes 28–34 s.
- **No change:** slopes and lateral motion. Pushes give no falls for any model.

### Diagnosis: per-speed tracking on the new plants

Steady state after 6 s, at 0 ms, cmd 2–6.
- thr = mean thigh rate [rad/s]; a bound shows as thr > 2.
- whl = mean wheel speed [rad/s].

| | cmd 3 | cmd 4 | cmd 5 | cmd 6 |
|---|---|---|---|---|
| m22 nominal | 2.93 (thr 0.1, whl 36) | 3.92 (thr 1.8) | 5.07 (thr 3.3) | 6.40 (thr 5.1) |
| m22 D33 | 3.35 (thr 1.5, whl 30) | 4.65 (thr 3.1) | 5.10 (thr 3.5) | **4.46 (thr 3.0)** |
| m22 N33 | 3.16 | 4.46 | 5.25 | **5.14 (thr 3.9)** |
| r14d D33 | 3.09 | 4.25 | 5.15 | **5.90 (thr 4.5)** |

**Reading:**
- m22 does switch into the bound on slow wheels, and does so earlier: at cmd 3 instead of cmd 4. It then overshoots the mid commands (cmd 4 → 4.65).
- At top commands it drops back out of the sprint gait: at cmd 6, speed falls to 4.5 and thigh rate to 3.0.
- The m-line "sprint rule" history may explain this (m15: wheel speeds shown +4 rad/s above 5 m/s, wheel target capped at 41) — not checked. The sprint mode may key on wheel speeds that the slow plant never reaches.
- r14d keeps its sprint on every plant. The physics therefore allows about 5.9–6.1 m/s at 33 rad/s.
- The damping model hurts m22 much more than the weaker-motor model. r14d is nearly indifferent to which model is used.
