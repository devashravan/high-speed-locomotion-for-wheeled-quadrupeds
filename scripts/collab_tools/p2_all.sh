#!/usr/bin/env bash
# Local chain (28 Nov): posture run p2 (mid / low speed teacher m3 into p1 @2080): train, keep the midway and last
# checkpoints (Mars disk), screen both in the dash (peak must stay >= 6.0), then their posture over commands 1-5
# against p1 @2080.  -> tools/p2_screen.txt, tools/cp_p2.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
bash d5_run_p2.sh || { echo "P2 launch failed"; exit 1; }
grep -a "TrackBCPPO\|exit\|Traceback" d5_train_p2.txt | cut -c1-200
grep -a "^update\|^kl_ppo\|d2_rmse_pteach_legs\|d2_frac_pteach" d5_train_p2.txt | cut -c1-230
CK=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p2/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tr "\n" " "' | tr -d '\r')
LAST=$(echo $CK | awk '{print $NF}'); MID=$(for c in $CK; do [ "$c" -ge 2160 ] && { echo $c; break; }; done)
[ -n "$LAST" ] || { echo "no checkpoints"; exit 1; }
echo "checkpoints: $CK   keeping $MID $LAST"
bash mars_cmd.sh "cd claude_stab; R=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p2 | tail -1); for f in \$R/model_*.pt; do case \"\$f\" in *model_$MID.pt|*model_${MID}_jit.pt|*model_$LAST.pt|*model_${LAST}_jit.pt) ;; *) rm -f \"\$f\" ;; esac; done; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh p2 $MID $LAST > /dev/null 2>&1
cat es_p2.txt es_p2_over95.txt > p2_screen_raw.txt 2>/dev/null
python ps_table.py p2_screen_raw.txt | tee p2_screen.txt
grep -a "disk low\|not exported\|Traceback" es_p2.txt | head -3
scp -q $K mars_cposture.sh p1_one.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; mv tools/mars_cposture.sh tools/cposture.sh; tmux new-session -d -s claude_cp \"bash tools/cposture.sh p2 p1_2080=pkg_p1_2080_c70 p2_$MID=pkg_p2_${MID}_c70 p2_$LAST=pkg_p2_${LAST}_c70\""
sleep 30
for i in $(seq 1 120); do bash mars_cmd.sh 'tmux has-session -t =claude_cp 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh 'cat claude_stab/speed/cp_p2.txt' > cp_p2.txt 2>&1
grep -a "CP_FAIL\|runs with" cp_p2.txt; grep -a "^T__c" cp_p2.txt | cut -c1-152
echo "P2_ALL_DONE $MID $LAST"
