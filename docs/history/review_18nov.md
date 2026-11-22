# Review of the Speed / Robust line: three mistakes, and four claims checked (18 Nov)

Source: an outside review of `docs/doc.md` §1-58, `CHANGES.md`, the README and the problem statement (17-18 Nov). This note keeps three of its points (1, 6, 7) and checks four of its claims against the record.

## 1. We optimised the 25 % and neglected the 60 %

- Score: real 100 m on a football field 60 %, hidden sim 25 %, report 10 %, novelty 5 %. One fall on hardware scores zero for that attempt; there are two attempts.
- The fastest policies (S6 1000, Robust3) are a gallop: ~60 % of the time no wheel on the ground, stances ~37 ms (fewer than two 50 Hz policy steps), thigh at its torque limit in swing, calf at 100 % torque at p95, and with 10 kg the knee near stall through landings (§44-46).
- On grass, with xTerra's motor curve described by xTerra as an approximation, this is the gait most likely to fall. Every speed run since §36 was scored on sim speed; hardware margins (torque reserve, calf stop, motor droop, landing loads) were checked, but never chose a run.
- **From now on:** the field attempt and the hidden-sim pass are the objectives. Sim top speed only breaks ties between equally safe checkpoints.

## 6. Yaw at speed was neglected

- At 6+ m/s the policies track about 20-40 % of a commanded yaw step (§42, §49.1: 4-12 % on the Speed line before Robust7.7). With 10 kg off-centre the gallop holds a steady ~0.2 rad/s yaw bias and follows ~10 % of a −1 rad/s correction (§58.3, §58.5).
- On the field a human driver steers the robot down the pitch. A blind gallop with little yaw authority and ~20 m drift per 100 m on rough ground (§39.2) is a fall and disqualification risk at 7 m/s; yaw control at high speed is also a scored criterion.
- **From now on:** yaw authority at the deploy limit (step, slalom, with and without 10 kg) is a pass / fail check for every candidate, next to Deva's sweep. Robust5 Y is the first run aimed at it.

## 7. Too much writing, not enough deciding

- `docs/doc.md` reached ~280 KB. Many sections end "implemented, not trained", and several mechanics claims were wrong and each launched a run:
  - §44.2: stance leg inferred ≤ 0.35 m; measured 0.37-0.38 (§45.4);
  - §46.2-46.3: front landing ahead of the hip as the cause of the pitch loss; Speed6 moved the landing and the loss stayed (§48.5);
  - §43: hand estimates of the reachable speed (8.5-9.0) that no run approached.
- Open questions to xTerra (COM shift: payload or whole robot; brushes; payload mount; how max vx is measured) were listed on 14 Nov and not sent, while three Robust runs trained against our worst-case reading of them.
- **From now on:** a doc section is written after a result, not before a run; each run states its question, its single change and its kill rule in three lines; questions to xTerra are sent the day they arise.

## Four claims checked

| claim | verdict | evidence |
|---|---|---|
| "Most runs change 5-10 things at once." | **Mostly true for 7-16 Nov, not for the last runs.** | Sprint4: 5 terms changed + 4 added (CHANGES §14). Sprint9: W1-W10, ten changes (§34). Speed5: 5 groups (W, H, E, S, T; CHANGES §35). Speed6: 5 (CHANGES §37). Robust7.7: 5 (L, F, C, A, E; §49). gait_eval failed and could not be attributed (CHANGES §9). Later runs were smaller: Robust2 / 3 / 4 three each; SpeedX one plant change + four reward drops; the four questions (§50) one change each; Robust5 E and Y one each (EY / EYS combine them). |
| "Checkpoints are judged by one dash (±0.1-0.2 m/s noise) and decisions are made on 0.1 m/s." | **True for held speed until 16 Nov, partly fixed since.** | Held speed = one 100 m dash per checkpoint (`motor_usage`), and neighbouring checkpoints differ by ±0.1-0.2 (§51.1). Speed5 → Speed6 (+0.15) and the "best checkpoint" picks rested on that. Since §51 runs are compared by the mean over checkpoints, which fixed one wrong verdict (Q2 anchor). Robustness was judged on more: stand-in 10 seeds (§38), Deva's sweep 3 seeds (§56-58); but step / bars tracks do not vary with the seed (§56.5), so those are one trial each. |
| "Bugs cost whole runs: envelope on randomised robots, lane gate that never fired, wheel slip from joint speed, symmetric rim-match." | **True; all four are documented.** | Envelope: Speed3 could not train above 7.8 for 750 iterations (§41). Lane gate: Robust7.7's lanes stayed at severity 0 for 1500 iterations (§52). Slip from joint speed: the "skid +0.5 m/s" and the `wheel_brake` / `touchdown_rim_match` terms charged the leg sweep (§43.2). Symmetric rim match: Speed5's front wheels landed at 22 rad/s and the run gained nothing (§45.4 point 4, §46.2 point 4). Each was found only after the run. |
| "Every run since 6 Nov warm-starts the same gait; that is why every lever gives back what another gains (§46.2 point 5)." | **First half true; the causal link is only half right.** | Every run since stride3_gait (6-7 Nov) is a warm start of its lineage (§46.4). That explains the plateau: no run left the gait basin. But §46.2 point 5 explains the give-back by physics: body speed is a momentum state and the stance terms (wheel, thigh, knee, pitch) rearrange around it, which would also happen in a new gait. The lineage keeps the ceiling fixed; it does not by itself cause the trade-off. |

## What the review got right that we keep

- The condim 6 vs 3 finding, the stance speed budget, the motor operating region: material for the report and novelty slots.
- Testing every checkpoint instead of trusting training metrics; Deva's sweep as the pre-submission check.
- The mirror-equivariant actor, the anchor ablation, the exact warm-start tools, refusing to edit constants, writing down negative results.
