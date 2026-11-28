#!/usr/bin/env bash
# Local: replay the sprint -> reverse battery scenario (random_cmds scenario seed 2, noise seeds 0-2) for named
# checkpoints of a D2 run on Mars, and for the other two random-command scenarios (seeds 0 and 1) as well.
# Usage: d14_replay.sh <run> <ckpt> [...]      Out: d14_replay_<run>.txt (verdict and peak pitch per segment)
cd "D:/inter iit/collab/tools"
RN=${1:?run}; shift
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d13_fall.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; [ \"\$(df -Pm / | awk 'NR==2 {print \$4}')\" -ge 600 ] || { echo 'disk low'; exit 1; }; while pgrep -f 'eval_scenario_dhav1w[.]py' > /dev/null; do sleep 10; done; C=\$PWD/ckpt; R=\$(basename \$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1)); A=''; for M in $*; do [ -f \$C/pkg_\${R}_\${M}_c70/model_jit.pt ] || { echo \"missing pkg \$M\"; exit 1; }; A=\"\$A ${RN}_\$M=\$C/pkg_\${R}_\${M}_c70/model_jit.pt\"; done; for S in 2 0 1; do echo \"######## random-commands scenario seed \$S\"; XT_D13_SEED=\$S ~/venvs/dhav/bin/python -W ignore tools/d13_fall.py speed/d13 \$A; done; find speed/d13 -name timeseries.npz -path '*${RN}_*' -delete" > d14_replay_$RN.txt 2>&1
grep -c . d14_replay_$RN.txt; grep "^########\|^====\|FAILED\|missing\|disk" d14_replay_$RN.txt
