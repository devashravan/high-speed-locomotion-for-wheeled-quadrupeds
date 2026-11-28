#!/usr/bin/env bash
# Local chain (28 Nov night, Codex 174; NO training): can a rear-knee damper in the wrapper stop p2 @2160 needing
# high-speed knee braking? Waits for chain3.sh. Variants (rear only, all commands): knee flick damping
#   kv1 / kv2 / kv3 = kv 1 / 2 / 3 N m per rad/s from calf angle -1.55 rad (thf=0 switches the front off)
#  1. 12-seed dash with MIRRORED braking: id + variants                              -> tools/ps_bmk.txt, bmk_dash.txt
#  2. physics-rate audit with plateau braking (how much braking above the mirrored
#     curve is still asked for; which way the knee moves there)                      -> tools/s3_bmk.txt
#  3. obstacle group, six noise seeds, MIRRORED braking: p2 + variants               -> tools/egj_bmk.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|d5|ey|ym)"'
waitfree() { for i in $(seq 1 360); do bash mars_cmd.sh "$BUSY" || break; sleep 20; done; }
for i in $(seq 1 360); do grep -qa "S3_DONE" s3_r1.txt 2>/dev/null && break; sleep 20; done
sleep 30; waitfree
python -m py_compile s3_sub.py pwrap.py || exit 1
V1="kv=1,thr=-1.55,thf=0"; V2="kv=2,thr=-1.55,thf=0"; V3="kv=3,thr=-1.55,thf=0"
scp -q $K mars_psearch.sh mars_mkt.sh mars_egj.sh pwrap.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab && mv tools/mars_psearch.sh tools/psearch.sh && mv tools/mars_mkt.sh tools/mkt.sh && mv tools/mars_egj.sh tools/egj.sh && tmux new-session -d -s claude_ps \"XT_LEG_BRAKE=mirror XT_PS_BASE=pkg_p2_2160_c70 bash tools/psearch.sh bmk id@ kv1@$V1 kv2@$V2 kv3@$V3\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/ps_bmk.txt" > ps_bmk.txt 2>&1
python ps_table.py ps_bmk.txt | tee bmk_dash.txt
bash mars_cmd.sh "cd claude_stab && bash tools/mkt.sh bmkv1 pkg_p2_2160_c70 '$V1' && bash tools/mkt.sh bmkv2 pkg_p2_2160_c70 '$V2' && bash tools/mkt.sh bmkv3 pkg_p2_2160_c70 '$V3'" | tail -3
bash s3_sub.sh bmk p2=pkg_p2_2160_c70 kv1=pkg_ps_bmkv1 kv2=pkg_ps_bmkv2 kv3=pkg_ps_bmkv3
grep -a "^== \|calf  \|limb cycle" s3_bmk.txt | cut -c1-200
bash mars_cmd.sh "cd claude_stab; tmux new-session -d -s claude_eg \"XT_LEG_BRAKE=mirror bash tools/egj.sh bmk p2=pkg_p2_2160_c70 kv1=pkg_ps_bmkv1 kv2=pkg_ps_bmkv2 kv3=pkg_ps_bmkv3\"" || exit 1
sleep 45; waitfree
bash mars_cmd.sh "cat claude_stab/speed/egj_bmk.txt" > egj_bmk.txt 2>&1
grep -a "measured\|EGJ_" egj_bmk.txt
echo CHAIN4_DONE
