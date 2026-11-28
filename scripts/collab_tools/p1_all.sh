#!/usr/bin/env bash
# Local chain (28 Nov): posture run p1 = train (d5_run_p1.sh), then screen the checkpoint near 75 actor updates and
# the last one: 12-seed dashes at 0 / 30 ms, dash posture, limit shares (e_screen.sh) -> tools/p1_screen.txt
cd "D:/inter iit/collab/tools"
bash d5_run_p1.sh || { echo "P1 launch failed"; exit 1; }
grep -a "TrackBCPPO\|exit\|Traceback" d5_train_p1.txt | cut -c1-200
grep -a "^update\|^kl_ppo\|d2_rmse_pteach_legs\|d2_rmse_pteach_wheels\|e_sprint_vx\|d2_frac_pteach" d5_train_p1.txt | cut -c1-230
CK=$(bash mars_cmd.sh 'ls claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p1/model_*_jit.pt | sed "s/.*model_\([0-9]*\)_jit.pt/\1/" | sort -n | tr "\n" " "' | tr -d '\r')
echo "checkpoints: $CK"
LAST=$(echo $CK | awk '{print $NF}')
MID=$(for c in $CK; do [ "$c" -ge 2080 ] && { echo $c; break; }; done)
[ -n "$LAST" ] || { echo "no checkpoints"; exit 1; }
XT_JOBS=13 bash e_screen.sh p1 $MID $LAST > /dev/null 2>&1
cat es_p1.txt es_p1_over95.txt > p1_screen_raw.txt 2>/dev/null
python ps_table.py p1_screen_raw.txt | tee p1_screen.txt
grep -a "^F__lat0" es_p1.txt | cut -c1-250
echo "P1_ALL_DONE $MID $LAST"
