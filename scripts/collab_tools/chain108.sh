#!/usr/bin/env bash
# Local chain (30 Nov ~10:00, NO training): the next teacher for the speed step = rear-thigh LEAD + rear-thigh STRIDE
# gain with EVERY rule behind the estimator veto (pwrap keys ev / evo, tested by test_ev.py: equal to Codex's lead-veto
# build, equal to m3 on every recorded obstacle row below 4.5 m/s). Base m3 @2380, FLIPPED law.
#   G = shake gate 4.0 + speed gate 5.6:6.4 + estimator veto 4.8:5.5 ; O = offset gate (command 5:6, wheel 30:36, veto)
#   tl  = lead 0.2                              (must reproduce lv: 6.356 / 17.74 s)
#   t05 = lead + stride 5 %
#   t10 = lead + stride 10 % + front knee 0.01 rad shorter      (the main candidate)
#   t15 = lead + stride 15 % + front knee 0.015 rad shorter
#  2a. 36-seed dashes 0 / 30 ms, the four teachers                    -> ps_tt.txt, tt_dash.txt
#  2b. obstacle group, noise seeds 0-11, t10                          -> egj_tt.txt
#  2c. push + delay groups, noise seeds 0 1 2, t10                    -> egj_ttd.txt
#  2d. obstacle group, noise seeds 0-11, t15                          -> egj_tt15.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
B=pkg_m3_2380_c70
python -m py_compile pwrap.py || { echo "pwrap syntax"; exit 1; }
sleep 2; waitfree
for k in 1 2 3; do scp -q $K pwrap.py d1_meas.py mars@10.61.0.192:claude_stab/tools/ && break; sleep 10; done
L="ld=0.2,ldm=rt"; G="qg=4.0,vg=5.6:6.4,ev=4.8:5.5"; O="gate=5:6,wg=30:36,evo=1"
V="tl@$L,$G t05@$L,agrt=0.05,$G t10@$L,agrt=0.10,$O,fc=-0.01,$G t15@$L,agrt=0.15,$O,fc=-0.015,$G"
S12='0 1 2 3 4 5 6 7 8 9 10 11'
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_D1_NSEED=36 XT_PS_BASE=$B bash tools/psearch.sh tt $V; XT_SEEDS='$S12' bash tools/egj.sh tt t10=pkg_ps_t10; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh ttd t10=pkg_ps_t10; XT_SEEDS='$S12' bash tools/egj.sh tt15 t15=pkg_ps_t15\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in ps_tt egj_tt egj_ttd egj_tt15; do
  for i in $(seq 1 1200); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tee tt_dash.txt; grep -a "^delay\|^cruise" $f.txt | cut -c1-150; grep -a "PS_FAIL\|Traceback" $f.txt | head -3;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain108_stage.txt
done
echo CHAIN108_DONE > chain108_done.txt; echo CHAIN108_DONE
