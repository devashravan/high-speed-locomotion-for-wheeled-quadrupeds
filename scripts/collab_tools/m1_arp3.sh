#!/usr/bin/env bash
# Planning fact 5 (Mars, no training): teammate B 8800 with the declared forward limit at 3.0 m/s (eval-only copy of the
# package, nothing else changed) on the full C screen (9 PS COMs x bars / uneven, delays, flat) + posture audit of its
# loaded runs; and 10 kg at the 9 COMs on flat at 3 m/s.
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$H/ckpt; cd $H
OUT=$H/speed/m1_arp3.txt; : > $OUT
P=$C/pkg_arpit_c3; mkdir -p $P; rm -rf $P/params; cp -r $C/pkg_arpit_c4/params $P/; cp $C/pkg_arpit_c4/model_jit.pt $P/
sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 4.0/- 3.0/" $P/params/deploy.yaml
grep -A2 "lin_vel_x:" $P/params/deploy.yaml | tr '\n' ' ' >> $OUT; echo >> $OUT
bash tools/c1_screen.sh arpit_c3 $P/model_jit.pt 16 >> $OUT 2>&1
$PY tools/c1_sum.py arpit_c3 c2a_1200 >> $OUT 2>&1
mkdir -p speed/m1arp3/arpit_c3
for d in speed/c1s_arpit_c3/P__*__s0 speed/c1s_arpit_c3/F__flat__s0 speed/c1s_arpit_c3/L__l0__bars__s0; do ln -sfn $H/$d speed/m1arp3/arpit_c3/$(basename $d); done
echo "######## posture, teammate B at 3 m/s (seed 0 of each case)" >> $OUT
$PY -W ignore tools/posture_audit.py speed/m1arp3 >> $OUT 2>&1
find speed/c1s_arpit_c3 -name "*.log" -delete
echo M1ARP3_DONE >> $OUT
