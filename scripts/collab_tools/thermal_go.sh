#!/usr/bin/env bash
# Heat-relevant torque table from runs already on Mars (no new sims). -> speed/thermal_table.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; S=speed/stops
$PY tools/thermal_table.py \
  "ys3_c6=$S/ys3_620_dash0_d0_s*" "ys3_c6_10kg=$S/ys3_620_dash10_d0_s*" "ys3_c6_turn=$S/ys3_620_turn_d0_s*" \
  "ys3_c7=speed/ys3_w0/ys3c70_s*" "ys3_c7_p90=speed/ys3_w0/ys3c70_p90_s*" \
  "tqf769=$S/tqf769_dash0_d0_s*" "tqwa750=$S/tqwa750_dash0_d0_s*" "clone718=$S/clone718_dash0_d0_s*" \
  "robust3=$S/robust3_dash0_d0_s*" "robust3_10kg=$S/robust3_dash10_d0_s*" > speed/thermal_table.txt 2>&1
cat speed/thermal_table.txt
