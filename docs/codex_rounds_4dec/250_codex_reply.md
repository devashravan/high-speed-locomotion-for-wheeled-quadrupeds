# m31 decision

**Use r10w90t27 as the baseline teacher and m26 @6000 as the start checkpoint. Keep m26’s per-cell gap as the promotion gate.** The W34 dash deficit of 10.7 mm is real for this teacher. The laptop test below shows that motor compliance alone does not require that deficit.

**1. The front-thigh trim is worth screening.** At W34 the front thigh was at +1.22 rad at each side’s closest approach on seeds 1 and 2. On top of r10w90t27, I subtracted `0.06 × clip((q + 0.020 × dq − 1.06) / 0.12, 0, 1)` radians from each front-thigh target. Here q is the observed absolute joint angle in radians and dq is rad/s. The 20 ms lookahead starts the trim as the front wheel swings back.

| W | Dash seeds | Smallest evaluator gap, baseline → trim (mm) | Worst motor duty with trim |
|---|---|---:|---:|
| 33 | 1, 2, 4 | 280.3 → 293.4 | 33.6% |
| 34 | 1, 2, 10 | 280.5 → 291.8 | 33.9% |
| 35 | 1, 2, 8 | 281.2 → 293.0 | 34.7% |

Each group includes the baseline’s worst seed from its 12-seed screen. All nine 0 ms dashes finished without self-contact. Each gained gap and cost 0.13–0.24 s over 100 m. W34 push seed 4 improved from 214.4 to 284.6 mm. At W35 the trim leaves only 0.3 percentage points of knee margin in the worst run, and any-wheel time above 35 rad/s rises from 13.7–13.9% to 20.7–22.3% on seeds 1/2. Keep it as a candidate pending the full matched-seed screen. [Wrapper and evaluator logs](./obj5/rt_runs/codex250_thigh/)

**2. Train with a soft floor at the selected teacher’s measured level.** With BC λ=1000, asking PPO to undo a labeled stride is a poor first experiment. Omitting the floor leaves the m30 mixing regression unaddressed. Use width 20 mm and weight 2 initially. Split dash from push recovery using the existing recovery mask. For baseline W34 at 0 ms, the respective onsets are 280.5 and 214.4 mm. The current lag-only patch charges the maximum penalty of 18 at that push minimum with a 283 mm floor. At 10/20 ms the two W34 laptop dash minima are 271.5/252.2 mm across seeds; 270/250 mm are provisional. Calibrate 30 ms and delayed pushes before assigning floors there. A soft penalty cannot guarantee a run minimum.

**3. Use the baseline on straight flat rows.** At W33 its worst wheel duty is 24.3%, versus 33.6% for r10w85 and a failing 35.3% for xrt10. Blocks failures are 13, 14 and 6 respectively, versus 5 for m26. Keep blocks on the parent and retain existing climb labels until slope results support a switch. Start from final m30 only if its full battery clears m26’s per-cell gaps.

At +100, continue toward 400 only if the student passes every motor at <35% on W33–35 at 0 ms, has zero own-pair contacts at 0–20 ms, and holds the selected teacher’s per-cell minima. Compare dash, push, W28 and tracking with m26 on matched seeds. For promotion, retain m26’s whole-run gap gate unless the lead accepts specific cell losses. Baseline dash changes versus m26 are −5.0, −10.7 and +9.9 mm at W33/34/35; push changes are −14.2, −8.7 and −6.0 mm.
