#!/usr/bin/env bash
# Local chain (30 Nov ~05:35, NO training): the final teacher candidates with the HARD yaw gate (rule fully off while
# |yaw command| >= 0.1). The soft yaw gate version u0 scored pushes 19 / 21 / 21 of 23 (m3 23): after a push the line
# hold asks for yaw for ~4 s, the rule was partly on while turning and the speed came back 0.2 m/s lower than m3's.
# The plain lead with the hard gate had scored 21 / 23 / 22. m3 @2380, FLIPPED law.
#   p1 = lead 0.2 + shake gate 4.0 + speed gate 5.6:6.4            (candidate teacher for run m5)
#   p2 = p1 + rear-thigh stride 10 %                              (candidate for m6)
#  1. 36-seed dashes 0 / 30 ms: p1, p2                              -> ps_pp.txt, pp_dash.txt
#  2. pushes + delay groups, noise seeds 0 1 2: p1, p2              -> egj_ppd.txt
#  3. obstacle group, six noise seeds: p1, p2                       -> egj_pp.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4"
V="p1@$G p2@$G,agrt=0.1"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh pp $V; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh ppd p1=pkg_ps_p1 p2=pkg_ps_p2; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh pp p1=pkg_ps_p1 p2=pkg_ps_p2\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_pp egj_ppd egj_pp; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${f#ps_}_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain99_stage.txt
done
echo CHAIN99_DONE > chain99_done.txt; echo CHAIN99_DONE
