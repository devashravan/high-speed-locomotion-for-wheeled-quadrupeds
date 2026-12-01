#!/usr/bin/env bash
# Local chain (30 Nov ~04:45, NO training): CONFIRM the rear-thigh phase lead on the calm gait (m3 @2380), FLIPPED law.
# 12-seed bench (chain95, ld_dash.txt): rear thigh lead 0.2 = peak 6.354 / held 6.228 / 100 m 17.73 s (base 6.196 /
# 6.092 / 18.01), same pitch, same wheel distance, no contacts at 0 or 30 ms.
#  1. physics-rate audit at command 7 (landing speed, tyre loads, flight share, stride, sweep): base, ld3, ld4 -> s3_ld.txt
#  2. 36-seed dashes 0 / 30 ms                                                              -> ps_le.txt, le_dash.txt
#     leb base | le1 rear thigh lead 0.1 | le2 0.2 | le3 0.3 | le4 0.2 over two steps (no gain at 25 Hz) | le5 0.4 over
#     two steps | le6 rear thigh lead 0.2 + front thigh lag 0.2
#  3. obstacle group, six noise seeds, for the 0.2 lead (pkg_ps_ld3)                          -> egj_ldo.txt
#  4. whole battery (93 / 114 cases), noise seeds 0 1 2, for the 0.2 lead                     -> egj_ldb.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
sleep 3; waitfree
XT_HOST=mars XT_LEG_BRAKE=mirror bash s3_sub.sh ld m3=$B ld3=pkg_ps_ld3 ld4=pkg_ps_ld4 2>&1 | tail -3
echo S3_STAGE_DONE > chain96_s3.txt
waitfree
for k in 1 2 3; do scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py && break; sleep 10; done
V="leb@gate=5:6 le1@ld=0.1,ldm=rt le2@ld=0.2,ldm=rt le3@ld=0.3,ldm=rt le4@ld=0.2,ldm=rt,ldk=2 le5@ld=0.4,ldm=rt,ldk=2 le6@ld=0.2,ldm=rt,le=-0.2,lem=ft"
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh le $V; XT_SEEDS='0 1 2 3 4 5' bash tools/egj.sh ldo ld3=pkg_ps_ld3; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0 1 2' bash tools/egj.sh ldb ld3=pkg_ps_ld3\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_le egj_ldo egj_ldb; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee le_dash.txt; grep -a "^delay" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain96_stage.txt
done
echo CHAIN96_DONE > chain96_done.txt; echo CHAIN96_DONE
