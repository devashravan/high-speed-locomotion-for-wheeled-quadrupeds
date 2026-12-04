#!/usr/bin/env bash
# Laptop -> Mars: gear-3 CMA chain 3 (4 Dec ~21:10): every candidate scored at 0 AND 20 ms (mean score), takeover at
# 5.5 m/s from 5 s (so it also happens at 20 ms), gap floor 293 mm at 0 ms, 260 at 20 ms = m36b 12-seed minima (wheels never closer),
# 60 gens x 9 candidates x 2 delays: A045 A035 A057 (rear-leg lag behind FL; family A).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" g3_cma.py $M:claude_stab/obj5/
cat > /tmp/g3c3.sh <<'EOF'
#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
export G3_VON=5.5 G3_T0=5.0 G3_GAPMIN=0:293,20:260
echo "start $(date +%H:%M)" > g3/chain3.log
for spec in "A045 A 0.45" "A035 A 0.35" "A057 A 0.57"; do
  set -- $spec
  $PY -W ignore g3_cma.py c3_$1 $2 $3 60 9 0,20 >> g3/chain3.log 2>&1
  echo "done $1 $(date +%H:%M) $(tail -1 g3/c3_$1.log)" >> g3/chain3.log
  rm -rf g3/tmp/*; df -h ~ | tail -1 >> g3/chain3.log
done
echo G3_CHAIN3_EXIT >> g3/chain3.log
EOF
scp -q -i "$K" /tmp/g3c3.sh $M:claude_stab/obj5/g3c3.sh
ssh -T -i "$K" $M "tmux new -d -s claude_gthree3 'bash \$HOME/claude_stab/obj5/g3c3.sh'; sleep 90; tail -3 ~/claude_stab/obj5/g3/c3_A045.log | cut -c1-400"
