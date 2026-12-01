#!/usr/bin/env bash
# Local chain (30 Nov ~05:40, NO training): make the rear-thigh stride gain LEGAL under wheels-never-closer.
# 36 seeds, flipped law: lead + gates (p1) 6.369 / 17.72 s, wheel distance 287.9 / 183.3; + stride 10 % (p2) 6.450 /
# 17.56 s but 278.9 / 187.5 (m3 282.6 / 170.0). Buy back 4+ mm at no delay: smaller stride or front knee shorter.
# All: lead 0.2 + shake gate 4.0 + speed gate 5.6:6.4, hard yaw gate. m3 @2380, 36 seeds 0 / 30 ms -> ps_qq.txt, qq_dash.txt
#   q1 stride 5 % | q2 stride 10 % + front knee -0.005 | q3 stride 10 % + front knee -0.01 | q4 stride 15 % + front knee -0.015
#   q5 stride 7.5 % | q6 stride 10 % + rear thigh centre 1.3 (the swing grows more at the back than at the front)
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
for i in $(seq 1 400); do [ -f chain99_done.txt ] && break; sleep 15; done
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4"; F="gate=5:6,wg=30:36"
V="q1@$G,agrt=0.05 q2@$G,agrt=0.1,$F,fc=-0.005 q3@$G,agrt=0.1,$F,fc=-0.01 q4@$G,agrt=0.15,$F,fc=-0.015 q5@$G,agrt=0.075 q6@$G,agrt=0.1,agc_rt=1.3"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh qq $V\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_qq; do
  for i in $(seq 1 900); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; python ps_table.py $f.txt | tee qq_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150
  echo "$f" >> chain100_stage.txt
done
echo CHAIN100_DONE > chain100_done.txt; echo CHAIN100_DONE
