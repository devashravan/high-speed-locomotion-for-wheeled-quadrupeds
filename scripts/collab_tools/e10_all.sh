#!/usr/bin/env bash
# Local: run e10 = the plainest compliant student: d2g @1528 distilled toward itself with ONLY the wheel-request bound
# (94 % of the wheel line, motoring faded 39 -> 39.8 rad/s, 40 rad/s target cap), NO leg trims at all. It answers what
# the wheel rule costs as a trained network when the posture is left exactly as the base's (obstacles, fast-turn yaw).
# Every trimmed student (e2, e5, e6, e8, e9) is 1-3 obstacle cases per 54 below the base and yaws less in a sprint
# turn. 10 warm-up + 150 actor updates, ramp 60, parent = 1528 on every row.
cd "D:/inter iit/collab/tools"
export XT_E2_RUN=e10 XT_E2_ROFF=0,0 XT_E2_WPROJ=0.94 XT_E2_WFADE=39.0
bash d5_run_e2.sh
