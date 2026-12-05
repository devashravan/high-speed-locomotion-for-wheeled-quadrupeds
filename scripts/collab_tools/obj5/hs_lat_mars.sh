#!/usr/bin/env bash
# Laptop -> Mars (5 Dec): the team lead's torque-study eval (eval_policy_dhav1w.py, copy evalhs_lat with varying latency +
# W damping), m36b @6997, flat forward sweep vx 5.0 / 6.0 / 6.5 / 7.0, 10 s each, W 34, measured leg curve, mirrored
# braking. Labels (-> Desktop\torque_study\<label without p0_>):
#   p0_m36b_6997_lat0      0 ms (reference, same physics otherwise)
#   p0_m36b_6997_lat0-20   delay varying 0-20 ms (redrawn ~every 100 ms), seed 1
#   p0_m36b_6997_lat0-20s2 same, seed 2
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" patch_hs_lat.py $M:claude_stab/obj5/
cat > /tmp/hslat.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab
rm -rf $H/evalhs_lat && cp -r $H/evalhs $H/evalhs_lat
$HOME/venvs/dhav/bin/python $H/obj5/patch_hs_lat.py $H/evalhs_lat/scripts || exit 1
cd $H/evalhs_lat
OUT=$H/speed/hs_measured; mkdir -p $OUT
POL=$H/ckpt/pkg_m36b_6997/final.pt; DEP=$H/ckpt/pkg_m36b_6997/deploy.yaml
run() { LAB=$1; shift
  ( export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 PYTHONPATH=$PWD/scripts XT_LEG_BRAKE=mirror XT_WHEEL_W=34 "$@"
    rm -rf $OUT/$LAB
    $HOME/venvs/dhav/bin/python scripts/eval_policy_dhav1w.py --policy $POL --deploy-cfg $DEP --label $LAB --terrain flat \
      --axes forward --vx 5.0 6.0 6.5 7.0 --duration 10 --transient 3 --leg-curve measured --out $OUT/$LAB > $OUT/$LAB.log 2>&1
    echo "$LAB exit $?" >> $OUT/$LAB.log ) }
run p0_m36b_6997_lat0 XT_LAT_MS=0,0 &
run p0_m36b_6997_lat0-20 XT_LAT_MS=0,20 XT_LAT_TAU_MS=100 XT_LAT_SEED=1 &
run p0_m36b_6997_lat0-20s2 XT_LAT_MS=0,20 XT_LAT_TAU_MS=100 XT_LAT_SEED=2 &
wait
echo HSLAT_EXIT
EOF
scp -q -i "$K" /tmp/hslat.sh $M:claude_stab/obj5/hslat.sh
ssh -T -i "$K" $M "tmux new -d -s claude_hslat 'bash \$HOME/claude_stab/obj5/hslat.sh > \$HOME/claude_stab/obj5/hslat.log 2>&1'; sleep 45; cat ~/claude_stab/obj5/hslat.log; tail -3 ~/claude_stab/speed/hs_measured/p0_m36b_6997_lat0-20.log"
