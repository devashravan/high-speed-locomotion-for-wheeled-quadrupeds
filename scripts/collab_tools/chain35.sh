#!/usr/bin/env bash
# Local chain (29 Nov, NO training). Run s3b reached the teacher's speed (12 seeds: 6.16-6.18 / 6.14-6.15) but sits at
# pitch -2.2 and flat wheel distance 278-281 / 195-206 (p2 on 36 seeds 283.2 / 197.5). s3a @2240 is the other way
# round: 6.097 / 6.170, distance 290.5 / 202.7, pitch -2.1. Both are small-step fine-tunes of p2 @2160, so:
#  1. 36-seed dashes of s3b @2240 and @2230                                     -> tools/ps_n36b40.txt, ps_n36b30.txt
#  2. weight combinations ("soups"), 12-seed dash screen like every checkpoint   -> tools/s3s_screen.txt
#       1 = 0.5 s3b_2240 + 0.5 s3a_2240            2 = s3b_2240 + 0.5 (s3a_2240 - p2)
#       3 = s3b_2240 + (s3a_2240 - p2)             4 = 0.75 s3b_2240 + 0.25 s3a_2240
#       5 = mean of s3b 2230 2240 2250 2260 2269   6 = p2 + 1.25 (s3b_2240 - p2)     7 = p2 + 1.5 (s3b_2240 - p2)
# One evaluator batch at a time; starts after the obstacle batch of chain34.
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
scp -q $K mars_soup.py mars@10.61.0.192:claude_stab/tools/soup.py || exit 1
B=ckpt/pkg_s3b_2240_c70/model_jit.pt; A=ckpt/pkg_s3a_2240_c70/model_jit.pt; P=ckpt/pkg_p2_2160_c70/model_jit.pt
S="~/venvs/dhav/bin/python -W ignore tools/soup.py"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_s3s && mkdir -p \$R && ls $A $B $P > /dev/null && $S \$R/model_1_jit.pt 0.5=$B 0.5=$A | tail -3 && $S \$R/model_2_jit.pt 1=$B 0.5=$A -0.5=$P | tail -2 && $S \$R/model_3_jit.pt 1=$B 1=$A -1=$P | tail -2 && $S \$R/model_4_jit.pt 0.75=$B 0.25=$A | tail -2 && $S \$R/model_5_jit.pt 0.2=ckpt/pkg_s3b_2230_c70/model_jit.pt 0.2=$B 0.2=ckpt/pkg_s3b_2250_c70/model_jit.pt 0.2=ckpt/pkg_s3b_2260_c70/model_jit.pt 0.2=ckpt/pkg_s3b_2269_c70/model_jit.pt | tail -2 && $S \$R/model_6_jit.pt 1.25=$B -0.25=$P | tail -2 && $S \$R/model_7_jit.pt 1.5=$B -0.5=$P | tail -2 && $S /tmp/claude_soup_probe.pt 0.5=$B 0.5=$A | grep -c 'max |diff|' && rm -f /tmp/claude_soup_probe.pt && ls \$R" 2>&1 | cut -c1-230 || { echo "soup build failed"; exit 1; }
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3b_2240_c70 bash tools/psearch.sh n36b40 s@gate=5:6; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3b_2230_c70 bash tools/psearch.sh n36b30 s@gate=5:6\"" || exit 1
sleep 45; waitfree
for n in n36b40 n36b30; do
  XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_$n.txt" > ps_$n.txt 2>&1
  grep -a "^delay" ps_$n.txt | cut -c1-200; python ps_table.py ps_$n.txt | tail -1
done
waitfree
XT_JOBS=13 bash e_screen.sh s3s 1 2 3 4 5 6 7 > /dev/null 2>&1
cat es_s3s.txt es_s3s_over95.txt > s3s_screen_raw.txt 2>/dev/null
python ps_table.py s3s_screen_raw.txt | tee s3s_screen.txt
grep -a "disk low\|not exported\|Traceback" es_s3s.txt | head -3
echo CHAIN35_DONE
