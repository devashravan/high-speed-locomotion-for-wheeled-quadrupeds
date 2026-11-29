#!/usr/bin/env bash
# Local chain (29 Nov, NO training). s3c obstacles x 3 seeds (egj_s3c.txt, of 54): 2180 50, 2190 52, 2200 51,
# 2210 47, 2220 47, 2230 47, 2240 51, 2250 51, 2260 52, 2269 50. Best = s3c @2260 (6.111 / 6.143, 288.7 / 199.2,
# pitch -1.9). s3b @2260 is the fast one (6.165 / 6.146, 277.9 / 194.9, pitch -2.2). Blends between the two:
#   1 = 0.5 s3c_2260 + 0.5 s3b_2260      2 = 0.67 s3c_2260 + 0.33 s3b_2260      3 = 0.33 s3c_2260 + 0.67 s3b_2260
#   4 = mean of s3c 2240 2250 2260 2269  5 = 0.5 (mean of s3c 2240..2269) + 0.5 (mean of s3b 2230..2269)
#  a. 12-seed dash screen of the blends                              -> tools/s3v_screen.txt
#  b. s3c @2260: 36-seed dashes, obstacle seeds 3 4 5, blocks 12 seeds -> ps_n36c60.txt, egj_s3d.txt, s4_blk_c60.txt
#  c. obstacle group x seeds 0 1 2 for the blends                    -> tools/egj_s3v.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
C=ckpt/pkg_s3c_; B=ckpt/pkg_s3b_; J=_c70/model_jit.pt
S="~/venvs/dhav/bin/python -W ignore tools/soup.py"
# package copies of s3a checkpoints that were not selected (the run folder keeps every model): free disk
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && du -sm ckpt/pkg_s3a_2180_c70 | cut -f1 && rm -rf ckpt/pkg_s3a_2180_c70 ckpt/pkg_s3a_2190_c70 ckpt/pkg_s3a_2200_c70 ckpt/pkg_s3a_2210_c70 ckpt/pkg_s3a_2220_c70 ckpt/pkg_s3a_2230_c70 ckpt/pkg_s3a_2250_c70 ckpt/pkg_s3a_2260_c70 ckpt/pkg_s3a_2269_c70; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_s3v && mkdir -p \$R && $S \$R/model_1_jit.pt 0.5=${C}2260$J 0.5=${B}2260$J | tail -2 && $S \$R/model_2_jit.pt 0.67=${C}2260$J 0.33=${B}2260$J | tail -2 && $S \$R/model_3_jit.pt 0.33=${C}2260$J 0.67=${B}2260$J | tail -2 && $S \$R/model_4_jit.pt 0.25=${C}2240$J 0.25=${C}2250$J 0.25=${C}2260$J 0.25=${C}2269$J | tail -2 && $S \$R/model_5_jit.pt 0.125=${C}2240$J 0.125=${C}2250$J 0.125=${C}2260$J 0.125=${C}2269$J 0.1=${B}2230$J 0.1=${B}2240$J 0.1=${B}2250$J 0.1=${B}2260$J 0.1=${B}2269$J | tail -2 && ls \$R | tr '\n' ' '" > s3v_build.txt 2>&1
grep -q "model_5_jit.pt" s3v_build.txt || { echo "soup build failed"; tail -5 s3v_build.txt | cut -c1-200; exit 1; }
waitfree
XT_JOBS=13 bash e_screen.sh s3v 1 2 3 4 5 > /dev/null 2>&1
cat es_s3v.txt es_s3v_over95.txt > s3v_screen_raw.txt 2>/dev/null
python ps_table.py s3v_screen_raw.txt | tee s3v_screen.txt
grep -a "disk low\|not exported\|Traceback" es_s3v.txt | head -3
waitfree
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
P2=""; for M in 1 2 3 4 5; do P2="$P2 s3v_$M=pkg_s3v_${M}_c70"; done
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && rm -rf speed/s4_o && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3c_2260_c70 bash tools/psearch.sh n36c60 s@gate=5:6; XT_SEEDS='3 4 5' bash tools/egj.sh s3d s3c_2260=pkg_s3c_2260_c70; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o c60_blocks=\\\$PWD/ckpt/pkg_s3c_2260_c70/model_jit.pt > speed/s4_blk_c60.txt 2>&1; rm -rf speed/s4_o; XT_SEEDS='0 1 2' bash tools/egj.sh s3v $P2\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36c60.txt" > ps_n36c60.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3d.txt" > egj_s3d.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_c60.txt" > s4_blk_c60.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3v.txt" > egj_s3v.txt 2>&1
grep -a "^delay" ps_n36c60.txt | cut -c1-200; python ps_table.py ps_n36c60.txt | tail -1
grep -a "measured\|FAIL" egj_s3d.txt | cut -c1-90
grep -a "^== " s4_blk_c60.txt | cut -c1-230
grep -a "measured" egj_s3v.txt | cut -c1-60
echo CHAIN42_DONE
