#!/usr/bin/env bash
# Local chain (28 Nov night; Claude vs Codex 175, NO training). Base p2 @2160.
#  1. Rear-knee target LEAD cap (pwrap rkc) under MIRRORED braking: 12-seed dash 0 / 30 ms    -> tools/ps_kc.txt, kc_dash.txt
#     variants rkc 0.8 / 0.7 / 0.6 / 0.5 rad (all commands), and rkc 0.6 with the front capped at 0.8
#  2. What touches first in the failing delayed runs (p2, mirrored, 30 ms; 12 seeds)       -> tools/s4_p2m.txt
#     and the same under plateau braking for comparison                                     -> tools/s4_p2p.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|d5|ey|ym)"'
waitfree() { for i in $(seq 1 360); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
python -m py_compile pwrap.py s4_coll.py patch_sub.py ps_table.py || exit 1
waitfree
scp -q $K mars_psearch.sh pwrap.py patch_sub.py s4_coll.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh kc id@ k80@rkc=0.8 k70@rkc=0.7 k60@rkc=0.6 k50@rkc=0.5 k60f@rkc=0.6,fkc=0.8\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_kc.txt" > ps_kc.txt 2>&1
python ps_table.py ps_kc.txt | tee kc_dash.txt
grep -a "PS_FAIL\|Traceback\|Error" ps_kc.txt | head -3
bash mars_cmd.sh "cd claude_stab; cp rith/scripts/eval_scenario_dhav1w.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python tools/patch_sub.py rith/scripts/eval_scenario_dhav1w_sub.py && ~/venvs/dhav/bin/python -m py_compile rith/scripts/eval_scenario_dhav1w_sub.py || exit 1; rm -rf speed/s4_m speed/s4_p; tmux new-session -d -s claude_s4 \"XT_LEG_BRAKE=mirror ~/venvs/dhav/bin/python -W ignore tools/s4_coll.py speed/s4_m p2_mirror=\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt > speed/s4_p2m.txt 2>&1; rm -rf speed/s4_m; XT_LEG_BRAKE=plateau ~/venvs/dhav/bin/python -W ignore tools/s4_coll.py speed/s4_p p2_plateau=\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt > speed/s4_p2p.txt 2>&1; rm -rf speed/s4_p\"" || exit 1
sleep 30; waitfree
bash mars_cmd.sh "cat claude_stab/speed/s4_p2m.txt" > s4_p2m.txt 2>&1
bash mars_cmd.sh "cat claude_stab/speed/s4_p2p.txt" > s4_p2p.txt 2>&1
grep -a "^== \|seed \|Traceback" s4_p2m.txt s4_p2p.txt | cut -c1-220
echo CHAIN5_DONE
