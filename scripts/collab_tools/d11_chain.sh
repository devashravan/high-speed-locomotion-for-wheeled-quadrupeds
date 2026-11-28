#!/usr/bin/env bash
# Local: full Objective D screen of d2f @1399, then the knee-stop analysis (saved traces) for 1076, d2b @1240, d2f @1399.
cd "D:/inter iit/collab/tools"
bash d5_full.sh d2f 1399
bash d10_run.sh b1d_1076 d2b214219_1240 d2f232352_1399 > /dev/null
grep -c . d10_knee.txt
