#!/usr/bin/env bash
# Local chain (29 Nov, NO training; nose-down teacher, checks of the round 2 winners). On R = rear fold alone:
#   F = R + rc 0.02 + fc -0.0125  -> 6.194 / 6.187, pitch -1.9, distance 281.4 / 209.7 (12 seeds)
#   A = R + rc 0.02 + ft -0.01    -> 6.142 / 6.188, pitch -2.0, distance 282.3 / 206.5
#  1. obstacle group x seeds 0 1 2, plateau (p2 53 of 54): F, A, rc 0.02 alone, rc 0.04 alone   -> tools/egj_p6.txt
#  2. 10 cm blocks, top command, 12 seeds, first-contact forensics for F (p2: 0 of 12, 178 mm)  -> tools/s4_blk_f.txt
#  3. 36-seed dashes at 0 / 30 ms for F (p2 on 36 seeds: 6.049 / 6.025, distance 283.2 / 197.5) -> tools/ps_n36f.txt
# NOTE: everything runs in tmux claude_eg. egj.sh waits for claude_ps to be gone, so it must never run inside a
# session called claude_ps (chain31 deadlocked that way).
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)"'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
R="kff=0,gate=5:6,wg=30:36,kfr=0.12"
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
A="--distance 100 --terrain blocks --terrain-height 0.10"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && bash tools/mkt.sh tf6 pkg_p2_2160_c70 '$R,rc=0.02,fc=-0.0125' | tail -1 && bash tools/mkt.sh ta6 pkg_p2_2160_c70 '$R,rc=0.02,ft=-0.01' | tail -1 && rm -rf speed/s4_o && tmux new-session -d -s claude_eg \"XT_SEEDS='0 1 2' XT_LEG_BRAKE=plateau bash tools/egj.sh p6 F=pkg_ps_tf6 A=pkg_ps_ta6 rc2=pkg_ps_trc2 rc4=pkg_ps_trc4; export XT_LEG_BRAKE=plateau; XT_S4_LAG=0 XT_S4_CMD=max XT_S4_ARGS='$A' $S4 speed/s4_o F_blocks=\\\$PWD/ckpt/pkg_ps_tf6/model_jit.pt > speed/s4_blk_f.txt 2>&1; rm -rf speed/s4_o; XT_D1_NSEED=36 XT_PS_BASE=pkg_ps_tf6 bash tools/psearch.sh n36f s@gate=5:6\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/egj_p6.txt" > egj_p6.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_blk_f.txt" > s4_blk_f.txt 2>&1
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_n36f.txt" > ps_n36f.txt 2>&1
grep -a "measured\|FAIL" egj_p6.txt | cut -c1-120
grep -a "^== \|seed " s4_blk_f.txt | cut -c1-220
grep -a "^delay" ps_n36f.txt | cut -c1-420
python ps_table.py ps_n36f.txt | tail -2
echo CHAIN32_DONE
