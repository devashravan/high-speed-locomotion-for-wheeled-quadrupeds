#!/usr/bin/env bash
# Local chain (30 Nov ~05:20, NO training): the teacher for run m5, with the rules acting in the REAL SPRINT ONLY.
# Found: the sprint rules switched on at wheel speed 34 rad/s, which the calm start reaches at 2.6 m/s (0.24 s before the
# largest nose dip of the launch: stride gain 20 % -> dip 4.6 deg) and which the robot also has while it rolls over the
# obstacle courses at 3.2 m/s (plain lead: obstacles 74 of 108; + shake gate 80, with 4 falls on blocks; lead + stride 20 %
# + shake gate 86 with 3 falls on blocks; m3 85 with 1 fall). Speed gate vg=5.6:6.4 = leg odometry (0.086 x wheel speed
# + 0.40 x thigh rate, largest over legs and stored frames: 3.4 at the launch dip, 4.7 at 4 m/s, 6.8-7.5 in the sprint).
# Laptop (2 seeds): lead + gates 6.377 peak / 17.65 s, dip 3.6; + stride 20 % 6.482 / 17.49 s, dip 3.6, wheels 5 mm
# closer; stride at the back end only keeps the wheels apart but lifts the nose to -3.3 .. -4.4 (knee coupling agk added).
# G = shake gate 4.0 + speed gate + soft yaw gate (for the push from the right). m3 @2380, FLIPPED law.
#  A. u0 = lead 0.2 + G: 36-seed dashes 0 / 30 ms -> ps_u0.txt | obstacles x 6 seeds -> egj_u0.txt | pushes + delay
#     groups x 3 seeds -> egj_u0d.txt
#  B. 12-seed dashes -> ps_uu.txt, uu_dash.txt: ub base | u1 / u6 / u2 = u0 + stride 10 / 15 / 20 % | u3 = u2 + wheel cap |
#     u4 / u5 = stride 30 % at the back end only + knee coupling 1.0 / 0.5 | u7 = 20 % back end + coupling 1.0
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
for i in $(seq 1 400); do [ -f chain97_done.txt ] && break; sleep 15; done
sleep 3; waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
G="ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4,smw=0.1:0.5"
V="ub@gate=5:6 u1@$G,agrt=0.1 u6@$G,agrt=0.15 u2@$G,agrt=0.2 u3@$G,agrt=0.2,wcap=39.2:40 u4@$G,agrt=0.3,agb=1,agk=1.0 u5@$G,agrt=0.3,agb=1,agk=0.5 u7@$G,agrt=0.2,agb=1,agk=1.0"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh u0 u0@$G; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh u0 u0=pkg_ps_u0; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh u0d u0=pkg_ps_u0; XT_PS_BASE=$B bash tools/psearch.sh uu $V\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_u0 egj_u0 egj_u0d ps_uu; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee ${f#ps_}_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain98_stage.txt
done
echo CHAIN98_DONE > chain98_done.txt; echo CHAIN98_DONE
