#!/usr/bin/env bash
# Laptop: speed-push step 2 screen on Mars (gear-3 step 1 comparator): sp2id / sp2kr / sp2ld / sp2kl, dash0 + dash20,
# W 34 / 35 / 33, seeds 0-11 (paired with sp_m36b seeds 0-11), 18 jobs.
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
for n in sp2id sp2kr sp2ld sp2kl; do
  ssh -T -i "$K" $M "mkdir -p claude_stab/ckpt/$n"
  scp -q -i "$K" pk/$n/final.pt pk/$n/deploy.yaml $M:claude_stab/ckpt/$n/
done
cat > /tmp/sp2.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H/obj5
export Z5_PY=$PY Z5_EV=$H/rith_slope Z5_JOBS=18 MUJOCO_GL=egl PYTHONUTF8=1
echo "start $(date +%H:%M)" > sp2.log
for n in sp2id sp2kr sp2ld sp2kl; do
  Z5_CELLS=dash0,dash20 $PY -W ignore zero5.py run sp2_$n=$H/ckpt/$n 0-11 34,35,33 >> sp2.log 2>&1
  echo "done $n $(date +%H:%M)" >> sp2.log
done
echo SP2_EXIT >> sp2.log
EOF
scp -q -i "$K" /tmp/sp2.sh $M:claude_stab/obj5/sp2.sh
ssh -T -i "$K" $M "tmux new -d -s claude_sptwo 'bash \$HOME/claude_stab/obj5/sp2.sh'; tmux ls | grep claude"
