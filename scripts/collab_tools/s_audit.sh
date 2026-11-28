#!/usr/bin/env bash
# Sprint reward audit (26 Nov, ChatGPT Round 97 item 2): frozen-actor rollouts (8 updates, all inside the 10-update
# critic warm-up, so the actor never changes) of YS3-620 (start) and S-RL1 @675 (slower after training), uncapped env,
# logging every reward term's rate on sprint samples. Which terms reward the slower gait? -> speed/s_audit.txt
cd $HOME/claude_stab
R1=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_srl1 | tail -1)/model_675.pt
: > speed/s_audit.txt
for pair in "ys3 " "s675 $PWD/$R1"; do
  set -- $pair
  N=$1; I=${2:-}
  if [ -n "$I" ]; then export INIT_CK=$I; else unset INIT_CK; fi
  XT_S_AUDIT=1 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45 bash tools/s1rl_run.sh 8 4096 saudit_$N
  echo "=== $N" >> speed/s_audit.txt
  grep -E "s_stats/s_(r_|vx|vcmd|sprint_frac|flight_phi)" saudit_$N.log | tail -60 | sort -u -t: -k1,1 >> speed/s_audit.txt
  rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_saudit_$N
done
echo AUDIT_DONE >> speed/s_audit.txt
