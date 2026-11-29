#!/usr/bin/env bash
# Local chain (29 Nov, NO training). Weight combinations of fine-tunes of p2 @2160 (chain35's build failed on my
# input-size guess in soup.py; fixed). s3b = fast (6.166 / 6.145 on 36 seeds) but pitch -2.2, flat wheel distance
# 277 mm, obstacles 47-52; s3a @2240 = 6.097 / 6.170, 290.5 mm, pitch -2.1, obstacles 104 of 108.
#   1 = 0.5 s3b_2260 + 0.5 s3a_2240            2 = s3b_2260 + 0.5 (s3a_2240 - p2)
#   3 = s3b_2260 + (s3a_2240 - p2)             4 = mean of s3b 2190 2210 2260 (the three best on obstacles)
#   5 = mean of s3b 2200 .. 2269 (8)           6 = 0.5 s3b_2190 + 0.5 s3b_2260
#   7 = 0.75 s3b_2260 + 0.25 s3a_2240
# 12-seed dash screen like every checkpoint -> tools/s3t_screen.txt ; then obstacle group x 3 seeds -> egj_s3t.txt
# Starts its evaluator batches only after chain36 has finished (marker: tools/ps_n36b19.txt).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
scp -q $K mars_soup.py mars@10.61.0.192:claude_stab/tools/soup.py || exit 1
C=ckpt/pkg_s3b_; J=_c70/model_jit.pt
B=${C}2260$J; A=ckpt/pkg_s3a_2240$J; P=ckpt/pkg_p2_2160$J
S="~/venvs/dhav/bin/python -W ignore tools/soup.py"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_s3t && mkdir -p \$R && ls $A $B $P > /dev/null && $S \$R/model_1_jit.pt 0.5=$B 0.5=$A | tail -3 && $S \$R/model_2_jit.pt 1=$B 0.5=$A -0.5=$P | tail -2 && $S \$R/model_3_jit.pt 1=$B 1=$A -1=$P | tail -2 && $S \$R/model_4_jit.pt 0.3333333=${C}2190$J 0.3333333=${C}2210$J 0.3333334=$B | tail -2 && $S \$R/model_5_jit.pt 0.125=${C}2200$J 0.125=${C}2210$J 0.125=${C}2220$J 0.125=${C}2230$J 0.125=${C}2240$J 0.125=${C}2250$J 0.125=$B 0.125=${C}2269$J | tail -2 && $S \$R/model_6_jit.pt 0.5=${C}2190$J 0.5=$B | tail -2 && $S \$R/model_7_jit.pt 0.75=$B 0.25=$A | tail -2 && ls \$R | tr '\n' ' '" > s3t_build.txt 2>&1
cut -c1-200 s3t_build.txt | tail -16
grep -q "model_7_jit.pt" s3t_build.txt || { echo "soup build failed"; exit 1; }
for i in $(seq 1 720); do [ -f ps_n36b19.txt ] && break; sleep 20; done
sleep 30; waitfree
XT_JOBS=13 bash e_screen.sh s3t 1 2 3 4 5 6 7 > /dev/null 2>&1
cat es_s3t.txt es_s3t_over95.txt > s3t_screen_raw.txt 2>/dev/null
python ps_table.py s3t_screen_raw.txt | tee s3t_screen.txt
grep -a "disk low\|not exported\|Traceback" es_s3t.txt | head -3
waitfree
P2=""; for M in 1 2 3 4 5 6 7; do P2="$P2 s3t_$M=pkg_s3t_${M}_c70"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh s3t $P2\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3t.txt" > egj_s3t.txt 2>&1
grep -a "measured" egj_s3t.txt | cut -c1-60
echo CHAIN37_DONE
