# 47 facts: raise m38a @7595's held and mean speed without losing its robustness (6 Dec 2026)

## Owner's request (6 Dec)

- m38a @7595 is very robust in every case (no self-contacts or falls) and covers the sim-to-real gaps. Its peak and mean
  speed are a bit lower, which is acceptable for the robustness.
- **Aim:** not peak speed. Raise **held and mean speed**, so the 100 m time drops in the normal case, at **15 / 20 ms
  latency**, and with a **10 kg payload**.
- **Venue:** hardware run on IIT Guwahati's maintained football field. Long-grass cases are not relevant; no
  football-field-specific terrain design (no overfitting).
- **No kp / kd robustness work.**
- Compare with our checkpoint that is good at this (F6 @299, d1b line). Implement the change *in m38a*, not by
  switching checkpoint. **m38a's current robustness must not be reduced.**
- Plan with Codex; reason deeply; take motivation from previous plans and their feedback.
- Owner scope (5 Dec): hardware latency ≤ 15-16 ms end to end; 20 ms is the margin.

## m38a @7595

- An MoE-line SSD distillation: m38 @7296 + 300 copy updates toward m38 with a **knee-fold floor** (calf targets ≥
  −2.2 rad front / −2.0 rear).
- Task Phase4-ObjD2, anchor m26 @6000, LR 1e-5 (`runs/m38a_7595/README.md`, `train/m38a.env`, `train/steer.py`).
- Same deploy contract as m36b / d1b.

## Same batteries for every policy (2,118 runs each; 33-35 rad/s wheel plants, measured leg curve, flip law)

### 100 m on the 33-35 rad/s wheel plants (2 seeds): t100 s, F fall, S self-contact
| policy | D33 0 | D33 15 | D33 20 | D35 0 | D35 15 | D35 20 | N33 0 | N33 15 | N33 20 | N35 0 | N35 15 | N35 20 | 30 ms D33 / N35 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m38a | 18.97 | 19.23 | 19.63 | 18.39 | 18.73 | 19.14 | 18.60 | 18.87 | 19.21 | 18.03 | 18.35 | 18.76 | 20.54 / 19.68 |
| F6 | 18.07 | 17.58 | 17.72 | 17.42 | 17.12 | 17.24 | 17.60 | 17.22 | 17.40 | 17.18 | 16.90 | 17.04 | 18.04S / 17.21 |
| d1b | 18.14 | 17.66 | 17.86 | 17.53 | 17.11 | 17.25 | 17.75 | 17.30 | 17.44 | 17.21 | 16.91 | 17.03 | 18.45S / 17.21S |
| m36b | 17.96 | 18.53 | 19.24 | 17.60 | 18.17 | 18.90 | 17.74 | 18.26 | 18.94 | 17.36 | 17.84 | 18.49 | 21.85S / 20.61 |

### Core (run_limits; D33 + N35, 2 seeds; random robots = the fixed 120 draws)
| policy | 100 m at 0 / 10 / 15 / 20 ms | contacts 0-20 ms | contacts 25 / 30 ms | payload 2.5-12.5 kg mean t100 at 0 / 20 ms | stop falls | random robots unloaded: held / mean100 / falls / contacts | loaded: held / falls / contacts |
|---|---|---|---|---|---|---|---|
| m38a | 18.50 / 18.48 / 18.79 / 19.19 | 0 | 0 | 22.33 / 22.07 | 4 | 4.88 / 4.51 / 0 / 4 | 4.71 / 3 / 5 |
| F6 | 17.62 / 17.22 / 17.24 / 17.38 | 0 | 3 | 19.65 / 19.20 | 0 | 5.38 / 4.97 / 1 / 16 | 5.18 / 8 / 23 |
| d1b | 17.67 / 17.28 / 17.28 / 17.44 | 0 | 6 | 19.69 / 19.22 | 0 | 5.33 / 4.95 / 1 / 15 | 5.18 / 12 / 23 |
| m36b | 17.66 / 17.75 / 18.18 / 18.87 | 0 | 1 | 21.83 / 21.82 | 4 | 4.95 / 4.56 / 0 / 15 | 4.75 / 2 / 11 |

### Launch (delay-sweep traces kept by run_limits; D33 + N35; step to 7 at t = 0 from a settled stand)
| policy | delay | stand pitch | peak nose-down above stand | crouch cm | time to 2.4 / 4 / 5 m/s | launch loss s (t100 - 100/held) |
|---|---|---|---|---|---|---|
| m38a | 0 ms | 3.07 | 0.49 | 2.9 | 0.78 / 2.11 / 3.09 | 1.60 |
| m38a | 20 ms | 3.03 | 0.53 | 5.4 | 0.84 / 1.87 / 2.46 | 1.28 |
| F6 | 0 ms | -0.03 | 0.82 | 3.6 | 0.74 / 1.72 / 2.56 | 1.43 |
| F6 | 20 ms | 0.05 | 1.01 | 3.9 | 0.81 / 1.46 / 2.05 | 1.22 |
| d1b | 0 ms | 0.06 | 3.16 | 3.8 | 0.71 / 1.71 / 2.61 | 1.46 |
| d1b | 20 ms | 0.16 | 2.87 | 3.9 | 0.78 / 1.48 / 2.08 | 1.32 |
| m36b | 0 ms | 2.97 | 0.42 | 4.3 | 0.74 / 1.98 / 2.85 | 1.74 |
| m36b | 20 ms | 2.95 | 0.48 | 6.9 | 0.78 / 1.77 / 2.35 | 1.25 |

### Gate (flip law, nominal wheel)
| policy | dash | gain | mid | launch | slope | lat | obst | push | payload | stand | mid_rms_0 | mid_rms_20 | stand_leg_rms | stand_creep_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m38a | 24/24 | 4/5 (fell 0, self 1) | 28/28 | 16/16 | 18/21 (fell 1, self 0) | 8/8 | 17/18 (fell 0, self 0) | 17/17 | 10/17 (fell 7, self 0) | 2/2 | 0.272 | 0.221 | 0.099 | 0.355 |
| F6 | 22/24 (fell 0, self 2) | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 12/18 (fell 0, self 6) | 17/17 | 13/17 (fell 4, self 1) | 2/2 | 0.142 | 0.105 | 0.014 | 0.490 |
| d1b | 24/24 | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 19/21 (fell 0, self 1) | 8/8 | 11/18 (fell 2, self 5) | 17/17 | 13/17 (fell 4, self 0) | 2/2 |  |  |  | 0.482 |
| m36b | 21/24 (fell 0, self 3) | 3/5 (fell 0, self 2) | 28/28 | 16/16 | 17/21 (fell 2, self 0) | 8/8 | 16/18 (fell 0, self 2) | 17/17 | 10/17 (fell 7, self 0) | 2/2 |  |  |  | 0.360 |

**Grass, football field** (`run_grass_battery`, firm / turf only, 15 / 20 ms, 8 runs each):

| Surface | m38a t100 / held | F6 t100 / held |
|---|---|---|
| dry firm flat | 17.98 / 5.98 | 16.52 / 6.56 |
| dry turf flat | 18.08 / 6.04 | 17.06 / 6.39 |
| dry firm bumpy | 19.08 / 5.75 | 17.79 / 6.22 |
| wet turf flat | 18.17 / 6.04 | 17.11 / 6.41 |

Self-contacts over all 96 runs: m38a 1, F6 6.

**100 m split into held speed and launch loss** (run_limits; D33 + N35, seeds 0-1; launch loss = t100 − 100 / held):

| Cell | m38a t100 / held / launch loss | F6 t100 / held / launch loss |
|---|---|---|
| unloaded 0 ms | 18.50 / 5.92 / 1.60 | 17.62 / 6.18 / 1.43 |
| unloaded 15 ms | 18.79 / 5.74 / 1.36 | 17.24 / 6.27 / 1.28 |
| unloaded 20 ms | 19.19 / 5.58 / 1.28 | 17.38 / 6.19 / 1.22 |
| **10 kg, 0 ms** | 23.00 / 5.10 / **3.37** | 20.25 / 5.31 / 1.42 |
| 10 kg, 20 ms | 22.12 / 4.96 / 1.94 | 19.78 / 5.41 / 1.29 |
| 5 kg, 0 ms | 19.98 / 5.48 / 1.72 | 18.98 / 5.68 / 1.37 |

- **Unloaded:** the gap is mostly held speed, and it grows with delay: −0.26 / −0.53 / −0.61 m/s at 0 / 15 / 20 ms.
- **10 kg:** the gap is mostly the launch (+1.95 s at 0 ms).
- m38a also tracks mid speeds worse: multi-seed rms 0.28 / 0.24 / 0.22 at 0 / 15 / 20 ms; F6 0.15 / 0.13 / 0.12.

**m38a's robustness edge** (run_limits axes; contacts are runs with any self or trunk contact):

| Axis | m38a | F6 | d1b |
|---|---|---|---|
| delay sweep 0-50 ms | 0 falls, 3 contacts | 2, 11 | 2, 14 |
| sensor delay on 20 ms | 0, 4 | 4, 13 | 2, 17 |
| supply sag ×0.95-0.7 | 0, 0 | 4, 4 | 4, 4 |
| soft ground 20 ms | 0, 1 | 0, 10 | 0, 12 |
| random robots: unloaded / loaded falls | 0 / 3 | 1 / 8 | 1 / 12 |
| random-robot contacts | 4 / 5 | 16 / 23 | 15 / 23 |
| grass contacts (96) | 1 | 6 | 17 |
| multi-seed obstacles (36) | 23, 0 falls | 20, 0 falls | 15, 1 fall |

**m38a's weak spots:**
- gate payload 10/17 (7 falls on loaded stops with the COM 7 cm forward), the same in every MoE policy;
- stop 7 → −2 at 0 ms falls 4/4 (out of the deploy command range);
- 4 falls on uneven ground at command 5;
- 4 falls on 15 cm steps;
- standing pitch 3° nose-down, launch peak +0.5° above it, crouch 5.4 cm at 20 ms.

## What earlier plans taught (feedback so far)

1. **Labels transfer speed; rewards and penalties don't** (the copy loss, λ 100-1000, dominates):
   - W1 arm b: r14d labels at command ≥ 5.5 on m22 matched r14d within about 0.2 s at every delay, but imported r14d's
     contacts (grass 28 / 96).
   - W1 arm a (PPO only) changed nothing.
   - Plan 40 d1a: R33 labels only on 15 / 20 ms rows of m36 gave −1 s at 20 ms, still 0.1-0.4 s short of R33; 30 ms got
     worse and grass contacts rose to 34 / 96.
   - Plans 43 / 44 / 46: hinge and acceleration rewards (F1-F3) changed nothing; copy releases alone changed nothing.
2. **Teacher wrappers work, and can be tested before training:** d1b + c8 (`eval_critic/launch_wrap.py`) was probed on
   the battery first. Its students F5 / F6 learned the fix (dip 3.2 → 0.8°) and kept or improved robustness.
3. **Continuations drift unheld rows:** every d1b continuation lost mid-band tracking until the r5 hold (identity
   calibration) was added.
4. **Randomisation packages are inconsistent, about at noise level.** The owner has dropped kp / kd work.
5. W1 arm c: an observation shift (wheel speed +4 rad/s seen by the policy, `eval_critic/wvel_wrap.py`) restored m22's
   sprint on the slow wheel: a cheap way to unlock a policy's own sprint.
6. Fine-tuning MoE-line checkpoints in our W33 task (m22's ObjD2 chain + `wheel_plant`) worked: d1a, e0-e2. m38a's own
   stage depends on MoE-side trainer patches that are not in this repo, so it would be fine-tuned in the W33 task with
   m38a as its own anchor (TrackBCPPO: copy rows at λ 1000; teacher rows via `XT_D2_P_JIT` gated by the flat / unloaded
   mask and optionally `XT_W33_LAG_SET`).

## Tools available

- `eval_critic/launch_wrap.py` (pitch-feedback leg offsets);
- `runs/m38a_7595/train/steer.py` (knee-fold floor, rate limits, braking ramp);
- `eval_critic/wvel_wrap.py` (wheel observation offset);
- `eval_critic/lag_wrap.py`;
- `eval_critic/run_limits.py`, `compare_policies.py` and the batteries.
