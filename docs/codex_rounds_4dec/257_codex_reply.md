# m36 launch decision

**Go to 6798 with rt3r25. Reserve the remaining 300 updates for a checkpoint that earns them.** Warm entry at 6.1 m/s still decayed to rolling. On W34, rt3r25 finished all 12 command-7 blocks10 runs at a clean mean of 2.39 m/s versus 2.02 for @6698. That supports testing whether PPO can close the remaining 0.61 m/s. Neither the objective nor the continuation rule needs a stride.

Keep the 0.002 copy multiplier on eligible obstacle rows, full teacher weight on eligible random_rough rows, the 35% cohort at 3.5–7.0, and the proposed anchors and rewards. The command range covers both rough columns. Keep rt3r25 unless a completed r40/r60 screen improves clean speed with no additional failures across matched cells, including command 4. Neither higher-bias result is in the supplied files.

**Before committing GPU time**, smoke one actual @6698 update with rt3r25 and restored terrain levels. Check final copy weights and row counts by tile and command, including launch. The patch applies the multiplier only inside the straight teacher band, and a later launch override can replace it. A nominal coefficient of 2 alone does not establish PPO dominance.

**At +100**, compare 12 unique paired seeds per cell against @6698. Count each fall, self-contact or unfinished run once. Average individual distance/time speeds over clean finishes.

- **Stop for regression** if blocks10 failures exceed **4 / 1 / 2 at W33 / W34 / W35**, respectively, any laptop motor rule fails, or a protected dash, slope, payload or push/brake gate fails. Add W34 blk10c4 for both checkpoints before deciding. rt3r25 failed 3/12 there versus 2/12 for rt3q10. Veto additional failures over @6698 there or on cmd2–6, and an increase above 0.15 m/s in mean absolute command-tracking error at any command. The reporter only prints command results.
- **Continue to +200** if those checks pass, W34 blocks10 reaches **2.30 m/s** and W34 un4c7 and blk5c7 at least hold their clean baselines (2.92 and 2.55 m/s) with all 12 finishes. Otherwise stop this branch and retain @6698. The 2.30 milestone and tracking tolerance are proposed decision thresholds. Keep 3.0 m/s at every W and the full mild-speed targets for final acceptance.
