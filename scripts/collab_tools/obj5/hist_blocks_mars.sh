#!/usr/bin/env bash
# Laptop: has ANY model we have been faster than ~2.1 m/s mean on 10 cm blocks? blocks10 (cmd 7, 100 m) at W34, seeds 0-5,
# 4 jobs (runs beside chain3's 18 so Mars stays near 20 evaluators). Packages re-laid out as <pkg>/final.pt + deploy.yaml.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
cat > /tmp/histblk.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5; C=$H/ckpt
mk() { n=$1; jit=$2; dep=$3; mkdir -p $C/hb_$n; cp $jit $C/hb_$n/final.pt; cp $dep $C/hb_$n/deploy.yaml; }
mk robust3 $C/pkg_robust3/model_1000_jit.pt $C/pkg_robust3/params/deploy.yaml
mk helnah $C/pkg_x_helnah/model_jit.pt $C/pkg_x_helnah/params/deploy.yaml
mk arpit $C/pkg_arpit_8800/model_jit.pt $C/pkg_arpit_8800/params/deploy.yaml
mk m17a $C/pkg_q_m17a/model_jit.pt $C/pkg_q_m17a/deploy.yaml
for p in pkg_m12_2740_c70 pkg_m14_3289_c70 pkg_s3d_2270_c70; do ls $C/$p/final.pt $C/$p/deploy.yaml > /dev/null || echo "MISSING $p"; done
ls $C/hb_*/
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=4 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > histblk.log
Z5_CELLS=blocks10 $PY -W ignore zero5.py run hb_robust3=$C/hb_robust3 hb_helnah=$C/hb_helnah hb_arpit=$C/hb_arpit hb_m17a=$C/hb_m17a hb_m12=$C/pkg_m12_2740_c70 hb_m14=$C/pkg_m14_3289_c70 hb_s3d=$C/pkg_s3d_2270_c70 0-5 34 >> histblk.log 2>&1
echo HISTBLK_EXIT >> histblk.log
EOF
scp -q -i "$K" /tmp/histblk.sh $M:claude_stab/obj5/histblk.sh
ssh -T -i "$K" $M "tmux kill-session -t claude_histblk 2>/dev/null; sleep 3; pgrep -fa 'hb_' | grep -v pgrep | head; tmux new -d -s claude_histblk 'bash \$HOME/claude_stab/obj5/histblk.sh > \$HOME/claude_stab/obj5/histblk_setup.txt 2>&1'; sleep 8; cat claude_stab/obj5/histblk_setup.txt; tail -3 claude_stab/obj5/histblk.log"
