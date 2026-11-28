#!/usr/bin/env bash
# Peak + air time of the non-flying families (YS3 / W3B / SX / S2A / S-RL / Stab2 / Arm20g / W3A) at their highest caps.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
A=""
for P in pkg_ys3_c70 pkg_w3b_587_c70 pkg_sx1_700_c70 pkg_sx1_750_c70 pkg_s2a_700_c70 pkg_s2a_779_c70 pkg_srl3_700_c70 \
         pkg_srl3_750_c70 pkg_stab2_c70 pkg_a20g_c70 pkg_capup_w3a_c70 pkg_capup_w2a_c70 pkg_ys3_620_c60; do
  J=$(ls $C/$P/*.pt 2>/dev/null | grep jit | head -1)
  [ -n "$J" ] && A="$A ${P#pkg_}=$J"
done
echo "policies: $A"
$PY tools/air_run.py $A
L=$(for x in $A; do echo -n "${x%%=*} "; done)
$PY tools/air_stops.py $L 2>&1 | grep -v dash10
