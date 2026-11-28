#!/usr/bin/env bash
# Local chain (28 Nov evening): full gate of one p3 checkpoint (tracking student of p2 @2160), one evaluator batch at a time.
#  1. turning at commands 1 / 2 / 4 against p2 and the teacher cm2          -> tools/ym_p3g.txt (via y_mid.sh)
#  2. braking from commands 2-5.5 to 0 against p2 (Codex 171)               -> tools/brake_p3.txt
#  3. obstacle group on six noise seeds                                     -> tools/egj_p3.txt
#  4. posture 3 / 5 / 7 (+ delay, payload), sprint turn, battery x 3 + obstacle wheel gap (s_gate.sh)
# Usage: p3_gate.sh <checkpoint number>
cd "D:/inter iit/collab/tools"
CK=${1:?checkpoint}; L=p3_$CK; P=pkg_p3_${CK}_c70
bash y_mid.sh p3g p2_2160=pkg_p2_2160_c70 t_cm2=pkg_ps_cm2 $L=$P > p3g_ym.txt 2>&1; tail -20 p3g_ym.txt
bash p3_brake.sh p3 p2_2160=pkg_p2_2160_c70 $L=$P > p3g_brake.txt 2>&1; tail -14 p3g_brake.txt
bash egj.sh p3 $L=$P > p3g_egj.txt 2>&1; tail -4 p3g_egj.txt
bash s_gate.sh $L $P > p3g_gate.txt 2>&1; tail -9 p3g_gate.txt
echo "P3_GATE_DONE $CK"
