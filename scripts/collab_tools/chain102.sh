#!/usr/bin/env bash
# Local chain (30 Nov, after the team lead's go at ~07:36: "Yes, train m5"): screens of run m5 = m3 @2380 + the rear-thigh
# timing lead copied in (Mars GPU, tmux claude_tr; teacher p1 = pwrap ld=0.2,ldm=rt,qg=4.0,vg=5.6:6.4; rows at 5 m/s or
# less held to m3 @2380 itself). Teacher, 36 seeds, FLIPPED law: 6.369 / 6.123, held 6.246, 100 m 17.72 / 18.98 s, wheel
# distance 287.9 / 183.3 mm, 0 delayed contacts, obstacles 91 of 108. m3: 6.199 / 6.060, 18.02 / 18.92 s, 282.6 / 170.0, 85.
#  1. wait for the run; log series                                                  -> m5_end.txt
#  2. packages for checkpoints 2420 .. last (every 40)
#  3. FLIPPED: 12-seed dash 0 / 30 ms per checkpoint                                 -> ps_m5f_<ck>.txt, m5_flip.txt
cd "D:/inter iit/collab/tools"
RN=m5
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
for i in $(seq 1 240); do mc "grep -qa 'PAYLOAD_DONE' claude_stab/payload_mars.log" && break; sleep 30; done
mc "cd claude_stab; grep -a ' exit [0-9]' $RN.log | tail -1; grep -ac Traceback $RN.log; for k in d2_rmse_pteach_legs d2_rmse_rest_legs kl_ppo jbc_grad_ratio m3_rmse_quiet_legs m3_rmse_shake_legs; do echo \"\$k: \$(grep -a \"mean \$k loss\" $RN.log | awk '{print \$NF}' | awk 'NR%30==1' | tr '\n' ' ')\"; done; echo \"m2_dash_vx_flip: \$(grep -a 'd2_stats/m2_dash_vx_flip' $RN.log | awk '{print \$NF}' | awk 'NR%30==1' | tr '\n' ' ')\"; echo \"m2_gap_under205_share_flip: \$(grep -a 'd2_stats/m2_gap_under205_share_flip' $RN.log | awk '{print \$NF}' | awk 'NR%30==1' | tr '\n' ' ')\"" > ${RN}_end.txt 2>&1
cat ${RN}_end.txt | cut -c1-170
LAST=$(mc "cd claude_stab; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN/ | grep -o 'model_[0-9]*_jit' | grep -o '[0-9]*' | sort -n | tail -1" | tail -1)
CK="2420 2460 2500 2540 2580 2620 2660 $LAST"; echo "checkpoints: $CK" | tee -a ${RN}_end.txt
mc "cd claude_stab; R=\$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RN | tail -1); for M in $CK; do P=ckpt/pkg_${RN}_\${M}_c70; [ -f \$R/model_\${M}_jit.pt ] || { echo \"missing \$M\"; continue; }; mkdir -p \$P; cp \$R/model_\${M}_jit.pt \$P/model_jit.pt; rm -rf \$P/params; cp -r ckpt/pkg_m3_2380_c70/params \$P/; done; ls -d ckpt/pkg_${RN}_* | wc -l" | tail -2
waitfree
PS=""; for M in $CK; do PS="$PS XT_PS_BASE=pkg_${RN}_${M}_c70 bash tools/psearch.sh m5f_$M s@gate=5:6;"; done
mc "cd claude_stab && find speed -name timeseries.npz -delete; rm -rf speed/d1/ps_* speed/hs_measured/ps_* speed/deva_sweep/egj_*; [ \$(df -Pm / | awk 'NR==2 {print \$4}') -ge 700 ] && tmux new-session -d -s claude_eg \"export XT_LEG_BRAKE=mirror; $PS\"" || { echo "flipped batch not started"; exit 1; }
sleep 60
: > ${RN}_flip.txt
for M in $CK; do
  f=ps_m5f_$M
  for i in $(seq 1 300); do mc "grep -qa 'PS_DONE\|PS_FAIL' claude_stab/speed/$f.txt 2>/dev/null" && break; sleep 20; done
  mc "cat claude_stab/speed/$f.txt" > $f.txt 2>&1
  echo "== $M (flipped braking)" >> ${RN}_flip.txt
  grep -a "^delay\|^cruise" $f.txt | cut -c1-150 >> ${RN}_flip.txt
  python ps_table.py $f.txt | tail -1 >> ${RN}_flip.txt
done
echo "=== FLIPPED law"; cat ${RN}_flip.txt | cut -c1-200
echo CHAIN102_DONE > chain102_done.txt; echo CHAIN102_DONE
