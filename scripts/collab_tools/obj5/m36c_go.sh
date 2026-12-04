#!/usr/bin/env bash
# Laptop (autopilot): m36c = from m36a @6996, teacher rt3r25 on all rough rows, + rough-tile wheel-gap floor 0.20 m
# (XT_M36_OBS_GAP), push-recovery floor 0.218 -> 0.228; 300 updates (7100 / 7200 / final 7295). On Mars: wait for m36b to
# finish, smoke, launch only if the smoke exits 0 and logs m36_obs_gap; checks at 7100 / 7200 / 7295 + 36-seed ext screens.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
sed -e 's/_m36a/_m36c/g; s/m36a_/m36c_/g; s/M36A_C/M36C_C/g; s/m36a\.log/m36c.log/g' m36a_check.sh > m36c_check.sh
sed -e 's/_m36a/_m36c/g; s/A=m36a_/A=m36c_/; s/M36AR_/M36CR_/' m36a_rules.sh > m36c_rules.sh
scp -q -i "$K" m36_setup.sh patch_m36.py patch_m36b.py m36c_check.sh zero5.py $M:claude_stab/obj5/
cat > /tmp/m36cgo.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; cd $H/m16p
until grep -q TRAIN_EXIT m36b.log 2>/dev/null; do sleep 20; done
mkdir -p checkpoints/m36a
L=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m36a | tail -1)
cp -n $L/model_6996.pt checkpoints/m36a/model_6996.pt
md5sum $L/model_6996.pt checkpoints/m36a/model_6996.pt
G="0.288,0.279,0.254,0.210,0.228,0.02,2.0"; OG="0.20,0.02,2.0,1.0"
bash $H/obj5/m36_setup.sh smoke m36c checkpoints/m36a/model_6996.pt $H/ckpt/pkg_rt3r25/final.pt "random_rough:19,obstacles:19" "" "" "3.5,7.0" 300 "" "$G" "$OG" > $H/obj5/m36csmoke.txt 2>&1
if grep -q "SMOKE_EXIT 0" m36csmoke.log && grep -aq "m36_obs_gap" /tmp/m36csmk.txt; then
  bash $H/obj5/m36_setup.sh go m36c checkpoints/m36a/model_6996.pt $H/ckpt/pkg_rt3r25/final.pt "random_rough:19,obstacles:19" "" "" "3.5,7.0" 300 "" "$G" "$OG" >> $H/obj5/m36csmoke.txt 2>&1
  echo M36C_LAUNCHED >> $H/obj5/m36csmoke.txt
  cd $H/obj5
  for it in 7100 7200 7295; do
    bash m36c_check.sh $it
    export Z5_PY=$HOME/venvs/dhav/bin/python Z5_EV=$H/rith_slope Z5_JOBS=8 MUJOCO_GL=egl PYTHONUTF8=1
    Z5_CELLS=blocks10,push $Z5_PY -W ignore zero5.py run x_m36c_$it=$H/ckpt/pkg_m36c_$it 12-35 35,34,33 > ext_m36c_$it.log 2>&1
    echo EXT_EXIT >> ext_m36c_$it.log
  done
else
  echo M36C_SMOKE_FAILED >> $H/obj5/m36csmoke.txt
fi
EOF
scp -q -i "$K" /tmp/m36cgo.sh $M:claude_stab/obj5/m36cgo.sh
ssh -T -i "$K" $M "tmux new -d -s claude_m36c 'bash \$HOME/claude_stab/obj5/m36cgo.sh'; tmux ls | grep claude"


