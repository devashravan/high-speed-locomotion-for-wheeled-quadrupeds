#!/usr/bin/env bash
# Local chain (29 Nov night, NO training): LAUNCH DIP bench on m1 @2460, second try. In chain58 I gave the dead band
# as "1" thinking degrees; pwrap takes it in units of sin(pitch) (default 0.035 = 2 deg), so the correction never
# acted, and gain 6 is above pwrap's limit of 5 so the whole batch stopped. Now: dead band 0.0175 (1 deg), error cap
# 0.06 (about 3.4 deg beyond the band), gains 2 / 3.5 / 5; nose-down beyond the band extends the front legs.
#   dash screen 12 seeds (base + 3 gains)                           -> tools/ps_p15.txt, p15_dash.txt
#   posture at 3 / 5 / 7, with delay and the two 10 kg cases        -> tools/p1_launch.txt
cd "D:/inter iit/collab/tools"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
B=pkg_m1_2460_c70; G="gate=5:6,dead=0.0175,emax=0.06"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; bash tools/mkt.sh tl2 $B '$G,kpf=2' > /tmp/claude_mkt.txt 2>&1; bash tools/mkt.sh tl3 $B '$G,kpf=3.5' >> /tmp/claude_mkt.txt 2>&1; bash tools/mkt.sh tl5 $B '$G,kpf=5' >> /tmp/claude_mkt.txt 2>&1; grep -c 'saved' /tmp/claude_mkt.txt; ls ckpt/pkg_ps_tl2/model_jit.pt ckpt/pkg_ps_tl3/model_jit.pt ckpt/pkg_ps_tl5/model_jit.pt && [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 600 ] && tmux new-session -d -s claude_ps \"export XT_LEG_BRAKE=plateau; XT_PS_BASE=$B bash tools/psearch.sh p15 base@gate=5:6 k2@$G,kpf=2 k3@$G,kpf=3.5 k5@$G,kpf=5\"" || { echo "launch batch not started"; exit 1; }
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/ps_p15.txt" > ps_p15.txt 2>&1
python ps_table.py ps_p15.txt | tee p15_dash.txt
grep -a "PS_FAIL\|Traceback" ps_p15.txt | head -3
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh m1_2460=\\\$PWD/ckpt/$B/model_jit.pt k2=\\\$PWD/ckpt/pkg_ps_tl2/model_jit.pt k3=\\\$PWD/ckpt/pkg_ps_tl3/model_jit.pt k5=\\\$PWD/ckpt/pkg_ps_tl5/model_jit.pt\"" || exit 1
sleep 45; waitfree
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_launch.txt; grep -a "^T__c7" p1_launch.txt | cut -c1-200
echo CHAIN59_DONE
