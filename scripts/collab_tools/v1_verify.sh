#!/usr/bin/env bash
# Local (28 Nov): verify the chosen package e6 @2000 against the old base 1528 on Mars with the team lead's eval over launch /
# uneven / stairs / 10 kg payload (mars_v1_verify.sh), compare the laptop zip's jit hash with the Mars package, and copy
# the plots to Desktop\torque_study\v1_<label>_<condition>\. Output: tools/v1_verify.txt
cd "D:/inter iit/collab/tools"
bash push_evalhs.sh || exit 1
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes mars_v1_verify.sh mars@10.61.0.192:claude_stab/tools/v1_verify.sh || exit 1
echo "laptop zip jit:"; md5sum "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/e6_2000_c70/model_2000_jit.pt" | cut -c1-32
bash mars_cmd.sh 'cd claude_stab && bash tools/v1_verify.sh e6_2000=$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt d2g_1528=$PWD/ckpt/pkg_2026-11-28_01-35-09_d2g_1528_c70/model_jit.pt' > v1_verify.txt 2>&1
grep -a "disk low\|already running\|missing\|Traceback\|exit [1-9]" v1_verify.txt | head -5
LABS=$(grep -a "^LABELS" v1_verify.txt | cut -d" " -f2-)
[ -n "$LABS" ] && XT_P0_OUT=v1_over95.txt bash p0_fetch.sh $LABS > /dev/null 2>&1
[ -n "$LABS" ] && bash mars_cmd.sh "cd claude_stab/speed/hs_measured && rm -rf $LABS; for L in $LABS; do rm -f \$L.log; done"
head -3 v1_verify.txt; grep -ac . v1_verify.txt
echo V1_LOCAL_DONE
