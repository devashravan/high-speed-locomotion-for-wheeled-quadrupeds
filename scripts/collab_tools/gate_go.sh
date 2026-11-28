#!/usr/bin/env bash
# Builds cap-6.0 copies of TQWA 750 / TQF 769 (deploy.yaml lin_vel_x max 7.0 -> 6.0 only), then runs gate_final.sh
# on all four (two at a time). Prints disk use before / after.
cd $HOME/claude_stab; C=$PWD/ckpt
echo "disk before: $(df -h ~ | tail -1)"; du -sh speed/stops speed/deva_sweep 2>/dev/null
for P in tqwa_750 tqf_769; do
  D=$C/pkg_${P}_c60; rm -rf $D; mkdir -p $D; cp -r $C/pkg_${P}_c70/params $C/pkg_${P}_c70/model_jit.pt $D/
  sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 7.0/- 6.0/" $D/params/deploy.yaml
  echo "$P deploy.yaml diff c70 -> c60:"; diff $C/pkg_${P}_c70/params/deploy.yaml $D/params/deploy.yaml
done
bash tools/gate_final.sh tqwa750_c70 $C/pkg_tqwa_750_c70/model_jit.pt &
bash tools/gate_final.sh tqf769_c70 $C/pkg_tqf_769_c70/model_jit.pt &
wait
bash tools/gate_final.sh tqwa750_c60 $C/pkg_tqwa_750_c60/model_jit.pt &
bash tools/gate_final.sh tqf769_c60 $C/pkg_tqf_769_c60/model_jit.pt &
wait
echo "disk after: $(df -h ~ | tail -1)"
echo GATES_ALL_DONE
