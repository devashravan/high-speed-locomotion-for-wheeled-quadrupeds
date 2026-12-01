#!/usr/bin/env bash
# Local chain (30 Nov, NO training). The teacher picked for distillation: cs8 = s3d @2270 + "calm whenever slow"
# (pwrap ga=1.0:30:36:5,cq=5:2.5,cqc=5; Mars ckpt/pkg_ps_cs8 = pkg_ps_tm3). So far under the FLIPPED law: peak
# 6.189 / 6.068, obstacles at the top command 31 of 36 (base 22 of 54), pushes 23 of 23. More evidence while the
# training run waits for the team lead's go:
#  1. whole 93-case battery, noise seed 0, FLIPPED law: teacher and base                 -> egj_c8full.txt
#  2. obstacle group, noise seeds 2 3 4 5, FLIPPED                                        -> egj_c8b.txt
#  3. 36-seed dashes at 0 / 30 ms, FLIPPED                                                -> ps_c8t36.txt
#  4. PLATEAU law (the law it was trained under): obstacle group seeds 0 1 2 + 12-seed dashes -> egj_c8p.txt, ps_c8p.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
sleep 30; waitfree
T=pkg_ps_cs8
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_cs* speed/deva_sweep/egj_c[34]*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 900 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh c8full cs8=$T base=pkg_ps_crb; XT_SEEDS='2 3 4 5' bash tools/egj.sh c8b cs8=$T; XT_D1_NSEED=36 XT_PS_BASE=$T bash tools/psearch.sh c8t36 s@gate=5:6; export XT_LEG_BRAKE=plateau; XT_SEEDS='0 1 2' bash tools/egj.sh c8p cs8=$T; XT_PS_BASE=$T bash tools/psearch.sh c8p s@gate=5:6\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in egj_c8full egj_c8b ps_c8t36 egj_c8p ps_c8p; do
  for i in $(seq 1 600); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt; grep -a "^delay" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_\|FAIL" $f.txt | cut -c1-110;; esac
done
echo CHAIN79_DONE > chain79_done.txt; echo CHAIN79_DONE
