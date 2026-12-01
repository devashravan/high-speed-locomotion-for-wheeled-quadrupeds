#!/usr/bin/env bash
# Local chain (30 Nov, NO training): the gate of the m5 PICK. Same as chain103.sh, but the obstacle group runs on six FRESH noise
# seeds 6-11 for the pick AND for m3 @2380 (the screen that chose the pick used seeds 0-5: winners of a screen are inflated).
# Usage: chain105.sh <pick> [<second>]   -> ps_m5g_<ck>.txt, egj_m5n.txt, egj_m5d.txt, egj_m5b.txt, egj_m5p.txt, ps_m5p.txt, s3_m5.txt, p1_m5f.txt ...


#  1. 36-seed dashes 0 / 30 ms, FLIPPED, both                                   -> ps_m5g_<ck>.txt
#  2. obstacle group, six noise seeds, FLIPPED, both                            -> egj_m5g.txt
#  3. push + delay groups, noise seeds 0 1 2, FLIPPED, both                     -> egj_m5d.txt
#  4. whole battery (93 / 114), noise seeds 0 1 2, FLIPPED, the pick            -> egj_m5b.txt
#  5. whole battery, noise seed 0, PLATEAU law, the pick; 12-seed dashes PLATEAU -> egj_m5p.txt, ps_m5p.txt
#  6. physics-rate audit at command 7, FLIPPED: m3, the pick                    -> s3_m5.txt
#  7. posture sweep, sprint turn, turning 1 / 2 / 4, braking, FLIPPED, the pick -> p1_m5f.txt, ey_m5f.txt, m5_ym.txt, m5_brake.txt
cd "D:/inter iit/collab/tools"
A=${1:?pick}; B2=${2:-}
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
PA=pkg_m5_${A}_c70; LIST="m5_$A=$PA"; PS="XT_D1_NSEED=36 XT_PS_BASE=$PA bash tools/psearch.sh m5g_$A s@gate=5:6;"; FL="ps_m5g_$A"
if [ -n "$B2" ]; then PB=pkg_m5_${B2}_c70; LIST="$LIST m5_$B2=$PB"; PS="$PS XT_D1_NSEED=36 XT_PS_BASE=$PB bash tools/psearch.sh m5g_$B2 s@gate=5:6;"; FL="$FL ps_m5g_$B2"; fi
sleep 3; waitfree
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/deva_sweep/egj_* speed/d1/ps_* speed/hs_measured/ps_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; $PS XT_SEEDS='6 7 8 9 10 11' bash tools/egj.sh m5n $LIST m3_2380=pkg_m3_2380_c70; XT_GROUP=D,G XT_SEEDS='0 1 2' bash tools/egj.sh m5d $LIST; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0 1 2' bash tools/egj.sh m5b m5_$A=$PA; export XT_LEG_BRAKE=plateau; XT_GROUP=A,B,C,D,E,F,G,H XT_SEEDS='0' bash tools/egj.sh m5p m5_$A=$PA; XT_PS_BASE=$PA bash tools/psearch.sh m5p s@gate=5:6\"" || { echo "batch not started"; exit 1; }
sleep 60
for f in $FL egj_m5n egj_m5d egj_m5b egj_m5p ps_m5p; do
  for i in $(seq 1 900); do mc "grep -qa 'EGJ_DONE\|PS_DONE\|EGJ_FAIL\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; mc "$BUSY"; [ $? -eq 1 ] && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "=== $f"; case $f in ps_*) python ps_table.py $f.txt | tail -1; grep -a "^delay\|^cruise" $f.txt | cut -c1-150;; *) grep -a "measured \|EGJ_" $f.txt | cut -c1-140; grep -a "FAIL" $f.txt | cut -d, -f1,2,5 | sort | uniq -c | sort -rn | head -12;; esac
  echo "$f" >> chain105_stage.txt
done
waitfree
XT_HOST=mars XT_LEG_BRAKE=mirror bash s3_sub.sh m5 m3=pkg_m3_2380_c70 m5_$A=$PA 2>&1 | tail -3
echo s3_m5 >> chain105_stage.txt
waitfree
L=m5f_$A; P=pkg_m5f_${A}_c70
mc "cd claude_stab && echo mirror > LEG_BRAKE_DEFAULT && cd rith/scripts && ~/venvs/dhav/bin/python -c 'import _actuator as a; print(\"rith brake mirror =\", a._XT_BRAKE_MIRROR)'; cd ~/claude_stab; rm -rf ckpt/$P; cp -r ckpt/$PA ckpt/$P; ls ckpt/$P | tr '\n' ' '" || { echo "setup failed"; exit 1; }
mc "cd claude_stab; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh e6_2000=\$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt $L=\$PWD/ckpt/$P/model_jit.pt\"" || exit 1
sleep 20
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_m5f.txt; grep -a "$L" p1_m5f.txt | cut -c1-240
bash e_yaw.sh $L e6_2000=pkg_e6_2000_c70 $L=$P > /dev/null 2>&1; cp ey_$L.txt ey_m5f.txt 2>/dev/null; grep -a "$L" ey_m5f.txt | cut -c1-60
bash y_mid.sh s3g p2_2160=pkg_p2_2160_c70 $L=$P > m5_ym.txt 2>&1; grep -a "$L" m5_ym.txt | cut -c1-60
bash p3_brake.sh s3 p2_2160=pkg_p2_2160_c70 $L=$P > m5_brake.txt 2>&1; sed -n "/== $L/,\$p" m5_brake.txt | cut -c1-200 | head -7
mc "rm -f claude_stab/LEG_BRAKE_DEFAULT; ls claude_stab/LEG_BRAKE_DEFAULT 2>&1 | tail -c 40"
echo posture >> chain105_stage.txt
echo CHAIN103_DONE > chain105_done.txt; echo CHAIN103_DONE
