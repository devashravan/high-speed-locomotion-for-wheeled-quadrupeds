#!/usr/bin/env bash
# Local chain (29 Nov, NO training): hand-over test, third step. my_screen.txt: the control (p2 below command 5,
# tqwa750 on straight commands above 6, command gate only) reproduces the donor: 6.505 / 6.557, dip 4.0, hips 5 deg in.
# Every variant that waits for the wheels to reach 30-39 rad/s is slow at no delay (5.39-5.74): the donor's own wheel
# speed sits inside that band, so the two gaits stay mixed. Now:
#   1 donor with hips out 0.03 / 0.03      2 hips out 0.06 / 0.06      3 hips out 0.09 / 0.07
#   4 plain donor, hand-over once the wheels pass 5 -> 15 rad/s (p2 does the first push)      5 same, 10 -> 20
#   6 hips out 0.06 / 0.06 + hand-over 5 -> 15
#  a. 12-seed dash screen                                   -> tools/mz_screen.txt
#  b. full gate of the plain command-gated wrapper (pkg_my_3_c70): battery x 3, posture, sprint turn
#                                                           -> tools/night_d12_my3.txt, p1_my3.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
P=ckpt/pkg_p2_2160_c70/model_jit.pt; T=ckpt/pkg_tqwa_750_c70/model_jit.pt
M="~/venvs/dhav/bin/python -W ignore tools/mixwrap.py"; G="gate=5:6,st=0.2:0.6"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf ckpt/pkg_my_1_c70 ckpt/pkg_my_2_c70 ckpt/pkg_my_4_c70 ckpt/pkg_my_5_c70 ckpt/pkg_my_6_c70 ckpt/pkg_mx_1_c70; R=logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-11-29_soup_mz && mkdir -p \$R && bash tools/mkt.sh th3 pkg_tqwa_750_c70 'gate=5:6,fh=0.03,rh=0.03' | tail -1 && bash tools/mkt.sh th6 pkg_tqwa_750_c70 'gate=5:6,fh=0.06,rh=0.06' | tail -1 && bash tools/mkt.sh th9 pkg_tqwa_750_c70 'gate=5:6,fh=0.09,rh=0.07' | tail -1 && $M $P ckpt/pkg_ps_th3/model_jit.pt \$R/model_1_jit.pt $G | tail -1 && $M $P ckpt/pkg_ps_th6/model_jit.pt \$R/model_2_jit.pt $G | tail -1 && $M $P ckpt/pkg_ps_th9/model_jit.pt \$R/model_3_jit.pt $G | tail -1 && $M $P $T \$R/model_4_jit.pt $G,wg=5:15 | tail -1 && $M $P $T \$R/model_5_jit.pt $G,wg=10:20 | tail -1 && $M $P ckpt/pkg_ps_th6/model_jit.pt \$R/model_6_jit.pt $G,wg=5:15 | tail -1 && ls \$R | tr '\n' ' '; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'" > mz_build.txt 2>&1
grep -q "model_6_jit.pt" mz_build.txt || { echo "mix build failed"; tail -4 mz_build.txt | cut -c1-200; exit 1; }
tail -1 mz_build.txt
waitfree
XT_JOBS=13 bash e_screen.sh mz 1 2 3 4 5 6 > /dev/null 2>&1
cat es_mz.txt es_mz_over95.txt > mz_screen_raw.txt 2>/dev/null
python ps_table.py mz_screen_raw.txt | tee mz_screen.txt
grep -a "disk low\|not exported\|Traceback" es_mz.txt | head -3
waitfree
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; df -Pm / | awk 'NR==2 {print \$4 \" MB free\"}'"
bash s_gate.sh my3 pkg_my_3_c70 > s_gate_my3.txt 2>&1
grep -a "measured\|fails:\|over all" night_d12_my3.txt | cut -c1-200
grep -a "^T__c[357] \|^T__c7_" p1_my3.txt | grep " my3 " | cut -c1-240
echo CHAIN52_DONE
