# 40: Claude ↔ Codex cross-critique, round 1 (4 Dec 2026)

## Inputs

- Facts: `40_facts.md`, the results of `40_m35_m36_analysis.md` without Claude's proposal.
- Independent plans:
  - Claude: `40_m35_m36_analysis.md`, section "Proposed next stages";
  - Codex: `40_plan_codex.md`, written without reading Claude's.
- Both plans independently put the same experiment first: reciprocal transfer between m36 (fastest at 0 ms) and R33 (fastest at 15-20 ms).

## Claude's critique of Codex's plan, and Codex's answers

| # | Claude's point | Codex |
|---|---|---|
| 1 | Adopt the reciprocal pilots (m36 base with R33 labels on delayed rows; R33 base with m36 labels at 0 ms) as Stage 1 | **Accepted.** Same training seed, row mix and screens for both pilots. |
| 2 | Delay gate: give R33 labels at ≥ 10 ms, not only 15-20. On the nominal robot at 10 ms, cmd 7, r14d is 0.70 s faster; at 30 ms, 3.6 s faster | **Counter-proposal, accepted by Claude.** m36 labels at 0 ms, extended to 5 ms only after a clean replay. R33 labels at 15-20 ms in qualified cells. 10 and 30 ms labels only where the same plant and command support them. Evaluate 5 and 10 ms as transition cells even when they carry no donor label. |
| 3 | The owner said not to resume R33's screens. Use R33 as the straight-row speed donor, and r14d's full battery for recovery candidates | **Accepted.** Similar dash times do not prove equal tracking or recovery. r14d also needs cell-level qualification, especially for contacts and loaded stops. Missing R33 cells run only when a stage depends on them, and only with the owner's OK. |
| 4 | Seeds: 2 for screens, 6 for promotion, 8 only for the finalist | **Accepted.** Held-out seeds for the finalist. Report paired differences and failure counts. |
| 5 | Promotion gate: every plant ≤ m36 + 0.1 s at 0 ms and ≤ R33 + 0.2 s at 15 / 20 ms, clean. Codex's +0.15 s gain at both delays becomes a stretch goal | **Accepted.** W1 c stays a 0 ms challenger on D35 and N35. |
| 6 | Grass gate ≤ 8/96, not ≤ 4/96 | **Accepted.** No falls and no paired per-surface time regression against m36. ≤ 4/96 is a stretch. Arm b's and r14d's counts show a transfer risk; they do not prove that delayed speed requires grass contacts. |
| 7 | Mid speed: R33 labels on delayed rows, calibrated m36 labels at 0 ms; narrow the shake rule only if 0 ms rms stays > 0.20 | **Accepted with qualification.** R33's 0.04-0.10 rms is unverified, since 0.04 is r14d on the nominal robot. Cover the 5.5-6.5 band. Narrow the shake rule only if an ablation links the bias to it; the wheel-relative bound is another candidate. |
| 8 | Order: actuator and timing DR as Stage 2, loaded stops as a parallel pilot (Stage 3), slopes and grass as Stage 4, sag and residual mismatch as Stage 5 | **Accepted.** Repeat the speed gate after integrating each block. |
| 9 | Hardware timing should not block Stage 1; start from r14d's delay mix | **Accepted.** 0/10/15/20/30 ms at 25/15/20/25/15 %. Reweight once timing is measured, and keep explicit endpoint coverage. |

## Codex's critique of Claude's proposal, and Claude's answers

| # | Codex's point | Claude |
|---|---|---|
| a | Delay inference from the 6-frame history is a hypothesis. Check for conflicting donor actions on similar histories, and test closed-loop behaviour around the label boundary | **Accepted.** Becomes a Stage 1 diagnostic. |
| b | Claims about R33 at 10 and 30 ms, and its mid-speed rms, are unverified. The 0.04 rms belongs to r14d on the nominal robot | **Accepted.** Unqualified cells keep parent labels or PPO. |
| c | Arm b proves transfer within 500 updates, not 300. It also carried a cost: grass 28/96, 0 ms nominal dash 16.81 s | **Accepted.** 200-300 updates is a pilot budget, with BC taper and BC / PPO gradient logging. |
| d | m36's slow bias runs up to cmd 6.5, not 5.5. The 0.15 rms gate is a stretch | **Accepted.** The mid band is 2-6.5, with signed held-speed error reported. Gate rms ≤ 0.20; 0.15 is a stretch. |
| e | D2 misses the 20 ms sensor-age case, gates contacts but not time, and lacks motor lag, delay drops and a wheel sag model | **Accepted.** Time gates against r14d (16.7 s for low kd and for 10 ms sensor age, 18.8 s for 20 ms sensor age). Motor lag, drops, and a wheel and leg sag model added. Leg and wheel friction DR go in the last block. |
| f | Keep load, slope and grass changes separately attributable. Grass needs its own stage, because a 12/96 gate would allow regression from m36's 10/96 | **Accepted.** Separate stages; the grass gate is ≤ 8/96 and not worse than m36. |
| g | The 5-10 ms crossover on the new wheel is unmeasured. Total mass does not scale dash time | **Accepted.** 5 and 10 ms are added to the new-plant screens. Mass is used only to pick the payload and plant model. |

## Result

Agreement in one round, with no point left open. The agreed plan is in `40_agreed.md`.

One item needs the owner's decision: qualifying R33's donor labels at 10 and 30 ms, and on mid rows, means running R33 cells that were left out when its screens were stopped.
