# 32: Claude's plan for r10 (grass robustness + same-side wheel contacts), 1 Dec 2026 ~15:55

Diagnosis (31): the contacts are FL-RL / FR-RR wheel touches; r9tb never saw turf (rolling resistance, softness) in
training and on turf its front thigh swings ~4 deg further back, the same-side axle gap falls from 0.25 to 0.17 m. A
hand-made guard fails (it breaks the stride). The anchor r7t2 collides on turf too (35 / 96), so BC to it holds the
colliding gait on those states. The fix has to come from training on turf with a signal before the contact.

## Stage r10 (base r9tb @89; trainer and teachers exactly r9t: anchor r7t2 @70, r5 mid teacher, ld30 sprint teacher w 3)
1. Env r10 = r7 env + turf DR, every env at reset: wheel rolling friction U(0.01, 0.022) (geom_friction axis 2; MJCF
   0.01 = firm) and wheel contact solref timeconst U(0.02, 0.045), dampratio U(1.0, 1.5) (custom event, wheels carry
   contact priority). Wheel sliding friction stays U(0.04, 1.5) per env. ~1/3 of envs stay near firm.
2. Gap reward (all rows): same-side axle gap g from joint positions (the FK of pwrap_of._side_gap), penalty
   ((0.23 - g) / 0.03)_+^2 summed over both sides, weight -2 (logged as Episode_Reward/r10_gap; tuned at update 10 if
   it is < 1 % or > 20 % of |total|). Episode still ends on a wheel-wheel contact.
3. Arm A (GPU 1): 1 + 2. Arm B (GPU 3): 1 + 2 + gap-gated BC release: on rows whose observed gap (newest frame) is
   below 0.24 m, the leg BC weights x 0.1 (clean dashes never go below 0.24 at 15 / 20 ms, so the sprint stays anchored).
4. 90 updates, seed 42, 4096 envs. Screens at 20 / 30 / 60 / 89: flat dash / dash65 / gain / launch (gate groups) and a
   grass subset (turf + long, flat + bumpy, dry + wet, 15 / 20 ms, 2 seeds = 32 runs; self-contact runs, falls, t100).
   Early stop at 20 / 30: any flat-dash contact or fall, flat t100 at 15 or 20 ms worse than r9tb by > 0.08 s, launch
   mu 0.2 height < 0.385.
5. Acceptance vs r9tb @89 (flip, matched seeds): grass battery self-contact runs <= 22 / 96 (half), no falls, mean
   grass t100 not worse by > 0.10 s; flat 100 m <= 16.64 / 16.73 s at 15 / 20 ms, dashes clean, clearance >= 0.052;
   multi-seed gate (obstacles, payload, kp / delay edges) not worse; mid rms <= r9tb + 0.005; pushes 17/17.
