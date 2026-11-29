#!/usr/bin/env bash
# Local chain (29 Nov, NO training): the full p2 gate for one stage 3 checkpoint, one evaluator batch at a time.
#  1. turning at commands 1 / 2 / 4 against p2                              -> tools/s3g_ym.txt   (y_mid.sh)
#  2. braking from commands 2-5.5 to 0 against p2                           -> tools/s3g_brake.txt
#  3. posture 3 / 5 / 7 (+ delay, payload), sprint turn, battery x 3 + obstacle wheel gap (s_gate.sh)
#                                                                            -> tools/s3g_gate.txt
# (obstacle group on six seeds is already done: egj_s3b.txt + egj_c40.txt)
# Usage: s3_gate.sh <run> <checkpoint>
cd "D:/inter iit/collab/tools"
RN=${1:?run}; CK=${2:?checkpoint}; L=${RN}_$CK; P=pkg_${RN}_${CK}_c70
[ "$(cat ACTIVE_HOST 2>/dev/null)" = mars ] || { echo "ACTIVE_HOST is not mars"; exit 1; }
bash s_gate.sh $L $P > s3g_gate.txt 2>&1; tail -9 s3g_gate.txt
bash y_mid.sh s3g p2_2160=pkg_p2_2160_c70 $L=$P > s3g_ym.txt 2>&1; tail -20 s3g_ym.txt
bash p3_brake.sh s3 p2_2160=pkg_p2_2160_c70 $L=$P > s3g_brake.txt 2>&1; tail -14 s3g_brake.txt
echo "S3_GATE_DONE $L"
