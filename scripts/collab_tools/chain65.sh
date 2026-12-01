#!/usr/bin/env bash
# Local chain (30 Nov, NO training): everything the model card of the SUBMISSION policy s3d @2270 needs (the team lead:
# "prepare the updated submission folder with model s3d_2270 ... push it to own fast").
#  1. the card's command sweep (xTerra's eval_policy_dhav1w.py, flat, 8 s per command)   -> tools/card_s3d_runs.csv, card_s3d_summary.csv
#  2. full gate: posture 3 / 5 / 7 (+ delay, payload), sprint turn, battery x 3 + obstacle wheel distance,
#     turning at 1 / 2 / 4, braking 2-5.5        -> p1_s3d_2270.txt, ey_s3d_2270.txt, night_d12_s3d_2270.txt, s3g_ym_d70.txt, s3g_brake_d70.txt
#  3. 36-seed dashes, obstacle seeds 3 4 5, 10 cm blocks 12 seeds   -> ps_n36d70.txt, egj_s3f.txt, s4_blk_d70.txt
#  then the m2a work that was waiting: chain63.sh (flipped-braking guards), chain64.sh (command limit 6.5 / 6.0).
# Starts after chain62 (marker tools/egj_m2d.txt).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f egj_m2d.txt ] && break; sleep 20; done
sleep 20; waitfree
B=pkg_s3d_2270_c70
scp -q $K mars_card_eval.sh mars@10.61.0.192:claude_stab/tools/card_eval.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; tmux new-session -d -s claude_cp \"bash tools/card_eval.sh s3d_2270 \\\$PWD/ckpt/$B/model_jit.pt\"" || exit 1
sleep 30; waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab/speed; tail -2 card_s3d_2270.log | cut -c1-200; cat card_s3d_2270/runs.csv" > card_s3d_runs.csv 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/card_s3d_2270/summary.csv" > card_s3d_summary.csv 2>&1
head -3 card_s3d_runs.csv | cut -c1-300
waitfree
bash s3_gate.sh s3d 2270 > /dev/null 2>&1
for f in ym brake; do cp s3g_$f.txt s3g_${f}_d70.txt; done
grep -a "measured\|fails:\|over all\|selfcol" night_d12_s3d_2270.txt | cut -c1-200
waitfree
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
scp -q $K mars_egj.sh mars@10.61.0.192:claude_stab/tools/egj.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/s4_o; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh n36d70 s@gate=5:6; XT_SEEDS='3 4 5' bash tools/egj.sh s3f s3d_2270=$B; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o d70_blocks=\\\$PWD/ckpt/$B/model_jit.pt > speed/s4_blk_d70.txt 2>&1; rm -rf speed/s4_o\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36d70.txt" > ps_n36d70.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3f.txt" > egj_s3f.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_d70.txt" > s4_blk_d70.txt 2>&1
grep -a "^delay" ps_n36d70.txt | cut -c1-130; grep -ao "finished.*" ps_n36d70.txt; python ps_table.py ps_n36d70.txt | tail -1
grep -a "measured\|FAIL" egj_s3f.txt | cut -c1-90
grep -a "^== " s4_blk_d70.txt | cut -c1-230
echo CHAIN65_GATE_DONE > chain65_done.txt
bash chain63.sh 2>&1 | tail -16
bash chain64.sh 2>&1 | tail -24
echo CHAIN65_DONE
