#!/usr/bin/env bash
# Local chain (28 Nov evening): tracking run p3 (teacher cm2 into p2 @2160): train, keep the midway and last
# checkpoints (Mars disk), screen both in the dash (mean peak must stay >= 6.0), then speed + posture over commands
# 1-6.5 against p2 @2160.  -> tools/p3_screen.txt, tools/cp_p3.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
bash d5_run_p3.sh || { echo "P3 launch failed"; exit 1; }
grep -a "TrackBCPPO\|exit\|Traceback" d5_train_p3.txt | cut -c1-200
grep -a "^update\|^kl_ppo\|d2_rmse_pteach_legs\|d2_frac_pteach" d5_train_p3.txt | cut -c1-230
CK=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p3/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tr "\n" " "' | tr -d '\r')
LAST=$(echo $CK | awk '{print $NF}'); MID=$(for c in $CK; do [ "$c" -ge 2240 ] && { echo $c; break; }; done)
[ -n "$LAST" ] || { echo "no checkpoints"; exit 1; }
[ -n "$MID" ] || MID=$LAST
echo "checkpoints: $CK   keeping $MID $LAST"
bash mars_cmd.sh "cd claude_stab; R=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p3 | tail -1); for f in \$R/model_*.pt; do case \"\$f\" in *model_$MID.pt|*model_${MID}_jit.pt|*model_$LAST.pt|*model_${LAST}_jit.pt) ;; *) rm -f \"\$f\" ;; esac; done; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_JOBS=13 bash e_screen.sh p3 $MID $LAST > /dev/null 2>&1
cat es_p3.txt es_p3_over95.txt > p3_screen_raw.txt 2>/dev/null
python ps_table.py p3_screen_raw.txt | tee p3_screen.txt
grep -a "disk low\|not exported\|Traceback" es_p3.txt | head -3
scp -q $K mars_cposture.sh p1_one.sh mars@10.61.0.192:claude_stab/tools/ || exit 1
PK="p2_2160=pkg_p2_2160_c70 p3_$MID=pkg_p3_${MID}_c70"
[ "$MID" != "$LAST" ] && PK="$PK p3_$LAST=pkg_p3_${LAST}_c70"
bash mars_cmd.sh "cd claude_stab; mv tools/mars_cposture.sh tools/cposture.sh; tmux new-session -d -s claude_cp \"XT_MS_CMDS='1 1.5 2 2.5 3 3.5 4 4.5 5 5.5 6 6.5' bash tools/cposture.sh p3 $PK\""
sleep 30
for i in $(seq 1 160); do bash mars_cmd.sh 'tmux has-session -t =claude_cp 2>/dev/null' || break; sleep 15; done
bash mars_cmd.sh 'cat claude_stab/speed/cp_p3.txt' > cp_p3.txt 2>&1
grep -a "CP_FAIL\|runs with" cp_p3.txt; grep -a "^T__c" cp_p3.txt | cut -c1-152
echo "P3_ALL_DONE $MID $LAST"
