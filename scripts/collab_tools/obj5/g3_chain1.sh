#!/usr/bin/env bash
# Laptop -> Mars: gear-3 CMA chain 2 (fixed fall score) (W 34, 0 ms, 30 gens x 18): A025 B025 A035 A045 B050 A057 (tags = family + lag).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" g3_cma.py $M:claude_stab/obj5/
cat > /tmp/g3c2.sh <<'EOF'
#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
echo "start $(date +%H:%M)" > g3/chain2.log
for spec in "A025 A 0.25" "B025 B 0.25" "A035 A 0.35" "A045 A 0.45" "B050 B 0.50" "A057 A 0.57"; do
  set -- $spec
  $PY -W ignore g3_cma.py c2_$1 $2 $3 30 18 0 >> g3/chain2.log 2>&1
  echo "done $1 $(date +%H:%M) $(tail -1 g3/c2_$1.log)" >> g3/chain2.log
  df -h ~ | tail -1 >> g3/chain2.log
done
echo G3_CHAIN2_EXIT >> g3/chain2.log
EOF
scp -q -i "$K" /tmp/g3c2.sh $M:claude_stab/obj5/g3c2.sh
ssh -T -i "$K" $M "tmux new -d -s claude_gthree 'bash \$HOME/claude_stab/obj5/g3c2.sh'; tmux ls | grep claude"
