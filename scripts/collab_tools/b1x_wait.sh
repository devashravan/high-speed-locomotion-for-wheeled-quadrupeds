#!/usr/bin/env bash
# b1x_wait.sh <run> [n x 30 s]: wait for the checkpoint tests of a B1 run, then print training read-outs and the table
cd $HOME/claude_stab; RN=$1
for i in $(seq 1 ${2:-18}); do
  grep -q B1_WATCH_DONE speed/b1_$RN.txt 2>/dev/null && break
  sleep 30
done
date +%H:%M; grep -a "$RN exit\|^start" $RN.log
echo "--- training (every ~10th iteration): contact cost, BC share / ratio / cos, drift from the hold target"
grep -a "b1_contact_fail\|b1_bc_frac\|jbc_grad_ratio\|jbc_grad_cos\|jbc_rmse_non_legs\|jbc_rmse_non_wheels" $RN.log \
  | awk '{printf "%s=%s  ", $(NF-1)=="loss:"?$(NF-2):$(NF-1), $NF} NR%6==0 {print ""}' | awk 'NR%10==1' | cut -c1-200
echo "--- tests"; grep -a "sc time\|policy\|DONE" speed/b1_$RN.txt 2>/dev/null
