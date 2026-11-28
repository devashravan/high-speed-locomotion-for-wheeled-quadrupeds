#!/usr/bin/env bash
# Local chain (28 Nov): full check of the two p2 checkpoints (mid / low speed posture student of p1 @2080):
# obstacle group on six noise seeds for both, then battery x 3 + obstacle wheel gap + sprint turn + posture at
# commands 3 / 5 / 7 for 2239, then for 2160.
cd "D:/inter iit/collab/tools"
bash egj.sh p2 p2_2239=pkg_p2_2239_c70 p2_2160=pkg_p2_2160_c70
bash s_gate.sh p2_2239 pkg_p2_2239_c70 > post7_2239.txt 2>&1; tail -12 post7_2239.txt
bash s_gate.sh p2_2160 pkg_p2_2160_c70 > post7_2160.txt 2>&1; tail -12 post7_2160.txt
echo POST_STEP7_DONE
