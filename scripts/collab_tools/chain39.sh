#!/usr/bin/env bash
# Local chain (29 Nov, NO training): finish the checks of the two speed candidates.
#   s3b @2260               36 seeds 6.165 / 6.146, distance 277.9 / 194.9, pitch -2.2, obstacles 103 of 108
#   blend 1 (pkg_s3t_1_c70) 12 seeds 6.129 / 6.147, distance 287.2 / 204.1, pitch -2.2, obstacles 52 of 54
#  1. blend 1: 36-seed dashes -> tools/ps_n36t1.txt ; obstacle seeds 3 4 5 -> tools/egj_s3u.txt
#  2. 10 cm blocks forensics, 12 seeds, both (p2: 0 of 12, 178 mm) -> tools/s4_blk_t1.txt, s4_blk_b60.txt
#  3. full p2 gate (battery x 3, turning, braking, posture) for s3b @2260, then for blend 1
#                                                         -> tools/s3g_*_b60.txt, s3g_*_t1.txt
# Starts after chain38 (marker tools/p10_dash.txt).
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 720); do [ -f p10_dash.txt ] && break; sleep 20; done
sleep 30; waitfree
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && rm -rf speed/s4_o && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=plateau; XT_D1_NSEED=36 XT_PS_BASE=pkg_s3t_1_c70 bash tools/psearch.sh n36t1 s@gate=5:6; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o t1_blocks=\\\$PWD/ckpt/pkg_s3t_1_c70/model_jit.pt > speed/s4_blk_t1.txt 2>&1; rm -rf speed/s4_o; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o b60_blocks=\\\$PWD/ckpt/pkg_s3b_2260_c70/model_jit.pt > speed/s4_blk_b60.txt 2>&1; rm -rf speed/s4_o; XT_SEEDS='3 4 5' bash tools/egj.sh s3u s3t_1=pkg_s3t_1_c70\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36t1.txt" > ps_n36t1.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_s3u.txt" > egj_s3u.txt 2>&1
for n in t1 b60; do XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_$n.txt" > s4_blk_$n.txt 2>&1; done
grep -a "^delay" ps_n36t1.txt | cut -c1-200; python ps_table.py ps_n36t1.txt | tail -1
grep -a "measured\|FAIL" egj_s3u.txt | cut -c1-90
grep -a "^== " s4_blk_t1.txt s4_blk_b60.txt | cut -c1-230
waitfree
bash s3_gate.sh s3b 2260 > /dev/null 2>&1
for f in gate ym brake; do cp s3g_$f.txt s3g_${f}_b60.txt; done
tail -9 s3g_gate_b60.txt | cut -c1-200
waitfree
bash s3_gate.sh s3t 1 > /dev/null 2>&1
for f in gate ym brake; do cp s3g_$f.txt s3g_${f}_t1.txt; done
tail -9 s3g_gate_t1.txt | cut -c1-200
echo CHAIN39_DONE
