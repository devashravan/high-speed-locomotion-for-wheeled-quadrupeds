#!/usr/bin/env bash
# Local: Objective D.6 second (last) trial d6b (28 Nov; d6a's terms sat on < 1 % of the batch: scrub at 6-7 m/s,
# wz 0.5 fell only 10-15 %, yaw slipped 0.02, inner rear at wz 1 still planted - tools/d20_d6a.txt; Codex 153).
# From the base d2g @1528 again, 10 warm-up + 240 actor updates, LR 2e-5. Versus d6a:
#   weights scrub 2.0, dwell 1.0, guard 2.0 (scrub : guard kept at d6a's 1 : 2 would be 4.0; 1 : 1 chosen)
#   on flat tiles with an unloaded robot (the only rows that earn the D.6 terms) the cohort mix is 60 % hard turns
#   (XT_D2_MIX_FLAT 0.05,0.05,0.10,0.10,0.10,0.60); every other row keeps d6a's mix; hard-stop practice 0.5 -> 0.25
#   sprint cohort, LR, exploration std, all holds: unchanged.
# Usage: d5_run_d6b.sh [smoke]
export XT_D6_RUN=d6b XT_D6_SCRUB=2.0 XT_D6_DWELL=1.0 XT_D6_GUARD=2.0 XT_D6_ITERS=250
export XT_D2_MIX_FLAT=0.05,0.05,0.10,0.10,0.10,0.60 XT_D6_STOP_FRAC=0.25
exec bash "D:/inter iit/collab/tools/d5_run_d6a.sh" "$@"
