#!/usr/bin/env bash
# Local: READ-ONLY speed comparison of the same training recipe on ub (run s3a, now) and on Mars (run p3, 28 Nov):
# the trainer's own "Computation / Iteration time / ETA" lines.  -> tools/ub_speed.txt
cd "D:/inter iit/collab/tools"
{
echo "=== ub s3a"
bash ub_cmd.sh 'cd $HOME/claude_stab; date -u +"%H:%M:%S UTC"; head -1 s3a.log | cut -c1-12,150-; grep -a "Learning iteration" s3a.log | tail -1; grep -a "Computation\|Iteration time\|Time elapsed\|ETA\|collection\|learning " s3a.log | tail -6 | cut -c1-120; ls -la --time-style=+%H:%M:%S logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_s3a/model_*0.pt | awk "{print \$6, \$7}" | sed "s#.*/##" | tr "\n" " "'
echo; echo "=== Mars p3 (same recipe, 4096 envs)"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab; grep -a "Computation\|Iteration time\|Time elapsed\|ETA\|collection\|learning " p3.log | tail -6 | cut -c1-120; ls -la --time-style=+%H:%M:%S logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p3/model_*0.pt 2>/dev/null | awk "{print \$6, \$7}" | sed "s#.*/##" | head -6 | tr "\n" " "'
} > ub_speed.txt 2>&1
cat ub_speed.txt
