# 43: agreed plan, next stage on the best d1b checkpoint (Claude + Codex, 5 Dec 2026)

## Sources

- Facts: `43_facts.md`.
- Codex's independent plan: summarised in the table below. Codex had the same facts; my proposal was not shown to it.
- This plan was numbered 42 at first. Renamed because another session's plan 42 (`42_f1.md`, arms f1-f3 from m36b)
  already uses that number.
- **Owner scope**, recorded in `42_f1.md` on 5 Dec: hardware latency is at most 15-16 ms end to end, so 20 ms is the
  margin; 30 / 40 ms cases and front-load braking are out of scope.

## Where the two plans differed, and the decision

| Item | Claude | Codex | Decision |
|---|---|---|---|
| Arms | control / DR + load / + launch / + turf | control / launch / launch + DR + load + obstacle practice / + turf | **Codex's order** (isolates the launch change first) |
| Launch threshold | absolute 1.5° nose-down | own standing pitch + 0.75°, first 1.2 s after the command step | **standing pitch + 0.75°**, clamped to a 0-3.5° reference (front-loaded robots stand at about 3°); window = straight forward command ≥ 2 m/s while vx < 0.85 × command, which covers every launch |
| Launch weight | 1.0 | 0.5, ramped over 30 updates | **1.0, ramped over 30 updates**: plan 41's knee hinge at 0.5 had no effect |
| Deep sag | – | 5 % at ×0.70-0.80 | **adopted** (d1b falls at sag ×0.7) |
| Front-load sprint practice | copy ×0.1 on loaded sprint rows | plus a reserved 25 % of loaded resets for 6-7.2 m/s front-load dashes, and 5 % more 10-12 cm obstacle approaches | **copy ×0.1 only.** The existing payload events already include front ±7 cm cases at 10 kg on 30 % of robots; new command / payload scheduling is left out of an unattended overnight run |
| Turf | rolling 0.01-0.025 on 50 % | 20 % of flat episodes: half rolling 0.012-0.020, half also softness (solref 0.04, 1.5) | **rolling 0.012-0.020 on 20 %**, no softness (mjlab has no geom solref randomisation; writing contact params by hand is too risky overnight) |
| Delay | d1b's mix | 0-30 ms at 20/15/20/30/10/5 % | **0 / 10 / 15 / 20 / 25 ms at 20 / 15 / 25 / 30 / 10 %** (owner scope), only on the randomised arms |
| LR, updates | 2e-5, 300 | 1e-5, 200 | **1e-5, 200** |
| r14 top teacher | off | the selected d1b JIT on the top rows, weight 3; hold 3 | **adopted** |

## Arms

All arms:
- warm start from the selected d1b checkpoint, with that checkpoint also as the anchor (λ 100);
- 4096 × 48 per update, 200 updates;
- launcher `scripts/rl_ownfast/r43_train.sh`, task Phase4-R43 (`phase4_r43_env_cfg.py`), trainer `rl/r43_bc.py`.

| Arm | Changes |
|---|---|
| **A** | control: same task and delay mix as d1b |
| **B** | A + launch nose-down hinge |
| **C** | B + `leg_motor_dr` + copy ×0.1 on randomised sprint rows and on loaded sprint rows + delay 0-25 ms |
| **D** | C + wheel rolling resistance |

`leg_motor_dr` settings in C and D:
- 70 % of robots randomised: kp ×0.75-1.2, kd ×0.7-1.3, ±5 % per joint;
- sag ×0.85-0.95 on 45 %, deep sag ×0.7-0.8 on 5 %;
- leg torque ×0.8-1.0 on 25 %;
- order: leg_motor_law → r1_motor → wheel_plant → leg_motor_dr. It replaces r1_motor's kp draw; reference robots are
  nominal.

## Not changed

- The deploy contract.
- The wheel band and 15 % hedge.
- Sensors and sensor noise.
- Stance rewards and the copy of stand rows.
- Knee limits.
- The obstacle and loaded-stop hold (weight 3).
- `_pitch_cost` (its 7° launch guard).

## Gates

**Screens:** at 50 / 100 / 150 / 200, 2 seeds. Finalists get 6 paired seeds.

**Speed:**
- Dashes clean, within 2 % of the parent at 0 / 15 / 20 ms on the four plants.
- Acceleration splits within 3 %.

**Launch:**
- peak nose-down ≤ standing pitch + 1°;
- crouch ≤ 2 cm;
- standing pitch, roll and height within 0.5° / 0.5° / 1 cm of the parent.

**Robustness (`run_limits`):**
- 25 / 30 ms: at most 2 wheel touches per 12 (report only; out of the owner's scope);
- no falls at sag ×0.7 or on soft ground, and fewer soft-ground contacts;
- random robots: at most 2 / 62 loaded falls, no unloaded falls, loaded median t100 within 3 % on paired finishers;
- front 2.5-12.5 kg dashes and stops.

**Standard batteries:**
- obstacles ≥ 23 / 36 (`run_multiseed`);
- no stance or manoeuvre regression in `run_gate`;
- no mismatch regression in `run_sim2real`;
- grass: no falls, at most 8 / 96 contacts.

**Knee rule** (`42_f1.md`): worst-knee share of the dash at ≥ 95 % torque < 35 %. Report only; no tool here measures
it at physics rate.

**Choosing:** among the arms that pass, pick the fastest paired grass t100, then loaded t100, then tracking error. Keep
the parent if none passes.

## Base checkpoint selection (5 Dec, 05:53)

d1b @40 / 80 / 120 / 150 / 170 / 190 / 199 were run on the same cells: delay 0-50 ms, payload 2.5-12.5 kg dashes,
stops, and the 120 random robots.

```
ckpt      | t100 0/10/15/20ms   cont0-20 | 25/30ms cont | pl@0 2.5-12.5 mean  pl@20 mean  plFall | stops fall | MC unl held/mean100/fall/cont | MC ld fall/cont/held | launch nose-down max / h-drop
d1b_40    | 17.98 / 17.33 / 17.32 / 17.41   0 |  5 | 19.77  19.22  0 | 0 | 5.33/4.95/3/19 | 10/26/5.17 | 3.4 / 3.9cm
d1b_80    | 17.82 / 17.35 / 17.34 / 17.44   0 |  4 | 19.75  19.25  0 | 0 | 5.34/4.95/1/19 | 8/25/5.17 | 3.3 / 3.7cm
d1b_120   | 17.75 / 17.27 / 17.30 / 17.43   0 |  3 | 19.70  19.22  0 | 1 | 5.33/4.96/3/22 | 11/23/5.15 | 3.3 / 3.8cm
d1b_150   | 17.69 / 17.29 / 17.32 / 17.43   0 |  5 | 19.68  19.23  0 | 0 | 5.30/4.94/1/22 | 13/26/5.17 | 3.3 / 3.9cm
d1b_170   | 17.77 / 17.31 / 17.33 / 17.47   0 |  5 | 19.73  19.23  0 | 1 | 5.33/4.94/0/25 | 10/24/5.17 | 3.3 / 3.5cm
d1b_190   | 17.73 / 17.30 / 17.30 / 17.49   0 |  4 | 19.71  19.25  0 | 0 | 5.32/4.95/2/21 | 9/23/5.16 | 3.3 / 3.6cm
d1b_199   | 17.67 / 17.28 / 17.28 / 17.44   0 |  6 | 19.69  19.22  0 | 0 | 5.33/4.95/1/15 | 12/23/5.18 | -
```

- All checkpoints are within noise of each other:
  - total falls 9-14 / 120;
  - 0-20 ms dashes clean, 10-20 ms times within 0.05 s;
  - launch dip 3.3-3.4° with a 3.5-3.9 cm crouch on all of them.
- **Base = @199.** It has the best 0 ms time (17.67 s), the fewest random-robot contacts (38), no stop falls, and the
  full battery is already on record. @80 has the fewest falls (9 vs 13), but that is not significant on 120 robots, and
  it is 0.15 s slower at 0 ms.
