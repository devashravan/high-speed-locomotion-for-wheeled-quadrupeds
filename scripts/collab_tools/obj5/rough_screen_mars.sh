#!/usr/bin/env bash
# Laptop: queue on Mars AFTER the m35 check chain (waits for M35_C6699_EXIT): severe-rough screen for an "all rough rows
# to the teacher" m36: un8c7 (uneven 8 cm, cmd 7, 60 m) at W34 for rt3q10, m35 @6500, m34 @6399, m26 @6000; seeds 0-11.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" zero5.py $M:claude_stab/obj5/
cat > /tmp/roughscr.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
until grep -q M35_C6699_EXIT m35_c6699.log 2>/dev/null; do sleep 30; done
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > roughscr.log
Z5_CELLS=un8c7 $PY -W ignore zero5.py run r8_rt3q10=$H/ckpt/pkg_rt3q10 r8_m35=$H/ckpt/pkg_m35_6500 r8_m34=$H/ckpt/pkg_m34_6399f r8_m26=$H/ckpt/pkg_m26_6000 0-11 34 >> roughscr.log 2>&1
echo ROUGHSCR_EXIT >> roughscr.log
df -Pm / | tail -1 >> roughscr.log
EOF
scp -q -i "$K" /tmp/roughscr.sh $M:claude_stab/obj5/roughscr.sh
ssh -T -i "$K" $M "tmux new -d -s claude_roughscr 'bash \$HOME/claude_stab/obj5/roughscr.sh'; tmux ls | grep claude"
