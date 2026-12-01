#!/usr/bin/env bash
# Local chain (29 Nov night, NO training): analysis before run m2a.
#  1. PUSH at top command, time course (battery case D:max_left; the failure reason is always "push: not recovered" =
#     the velocity error never stays inside 1.5 x its pre-push level for 0.5 s within 4 s): p2, m1 @2460, the fast donor
#     tqwa @750 alone, and the wrapper with the later hand-back (mp_6)        -> tools/pushdiag.txt
#  2. LAUNCH correction, gentler variants, posture with delay and loads (gain 3.5 / out 8:16 helped unloaded and
#     loaded but made the delayed launch worse): gain 2 out 8:16, gain 2 out 5:10, gain 3.5 out 5:10 -> tools/p1_launch3.txt
#  3. FLIPPED braking + 30 ms, first-contact forensics on the flat dash for m1 @2460 (34 of 36 runs touch wheels):
#     which wheels, when, at what speed                                        -> tools/s4_m46m.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_scenario_dhav1w[.]py" > /dev/null'
waitfree() { for i in $(seq 1 480); do XT_HOST=mars bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
waitfree
scp -q $K mars_pushdiag.py mars@10.61.0.192:claude_stab/tools/pushdiag.py || exit 1
C=ckpt; PYM="~/venvs/dhav/bin/python -W ignore"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/pd && tmux new-session -d -s claude_s4 \"XT_LEG_BRAKE=plateau $PYM tools/pushdiag.py speed/pd p2=\\\$PWD/$C/pkg_p2_2160_c70/model_jit.pt m1_2460=\\\$PWD/$C/pkg_m1_2460_c70/model_jit.pt tqwa750=\\\$PWD/$C/pkg_tqwa_750_c70/model_jit.pt mp6=\\\$PWD/$C/pkg_mp_6_c70/model_jit.pt > speed/pushdiag.txt 2>&1; rm -rf speed/pd\"" || exit 1
sleep 30; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/pushdiag.txt" > pushdiag.txt 2>&1
grep -a "^== \|recovered\|tolerance" pushdiag.txt | cut -c1-200
B=pkg_m1_2460_c70; G="gate=5:6,dead=0.0175,emax=0.06"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && bash tools/mkt.sh tla $B '$G,kpf=2,wo=8:16' > /tmp/claude_mkt.txt 2>&1; bash tools/mkt.sh tlf $B '$G,kpf=2,wo=5:10' >> /tmp/claude_mkt.txt 2>&1; bash tools/mkt.sh tlg $B '$G,kpf=3.5,wo=5:10' >> /tmp/claude_mkt.txt 2>&1; grep -c saved /tmp/claude_mkt.txt; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh m1_2460=\\\$PWD/ckpt/$B/model_jit.pt la=\\\$PWD/ckpt/pkg_ps_tla/model_jit.pt lf=\\\$PWD/ckpt/pkg_ps_tlf/model_jit.pt lg=\\\$PWD/ckpt/pkg_ps_tlg/model_jit.pt\"" || exit 1
sleep 45; waitfree
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_launch3.txt; grep -a "^T__c7" p1_launch3.txt | cut -c1-140
S4="~/venvs/dhav/bin/python -W ignore tools/s4_coll.py"
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/s4_o && tmux new-session -d -s claude_s4 \"XT_LEG_BRAKE=mirror XT_S4_LAG=30 XT_S4_CMD=max XT_S4_ARGS='--distance 100' $S4 speed/s4_o m1_2460_flip30=\\\$PWD/ckpt/$B/model_jit.pt p2_flip30=\\\$PWD/ckpt/pkg_p2_2160_c70/model_jit.pt > speed/s4_m46m.txt 2>&1; rm -rf speed/s4_o\"" || exit 1
sleep 45; waitfree
XT_HOST=mars bash mars_cmd.sh "cat claude_stab/speed/s4_m46m.txt" > s4_m46m.txt 2>&1
grep -a "^== \|seed " s4_m46m.txt | cut -c1-230 | head -30
echo CHAIN61_DONE
