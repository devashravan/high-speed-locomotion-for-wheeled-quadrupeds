#!/usr/bin/env bash
# Laptop -> Mars: gear-3 chain 4 with pycma (4 Dec ~21:25). Waits for chain 3's A045 to finish, stops chain 3, then:
# p4_A045 (warm start from c3_A045's mean, sigma 0.3), p4_A035, p4_A057 (fresh, sigma 0.5); 60 gens x pop 9 x delays 0,20;
# takeover 5.5 m/s from 5 s; gap floor 293 (0 ms) / 260 (20 ms).
cd "/d/inter iit/collab/obj5"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
scp -q -i "$K" g3_pycma.py g3_cma.py $M:claude_stab/obj5/
cat > /tmp/g3c4.sh <<'EOF'
#!/usr/bin/env bash
cd $HOME/claude_stab/obj5
PY=$HOME/venvs/dhav/bin/python
until grep -q "^done" g3/c3_A045.log 2>/dev/null; do sleep 15; done
tmux kill-session -t =claude_gthree3; sleep 5; rm -rf g3/tmp/*
export PYTHONPATH=$HOME/claude_stab/pylib G3_VON=5.5 G3_T0=5.0 G3_GAPMIN=0:293,20:260
echo "start $(date +%H:%M)" > g3/chain4.log
$PY -W ignore g3_pycma.py p4_A045 A 0.45 60 9 0,20 g3/c3_A045.json 0.3 >> g3/chain4.log 2>&1
for spec in "A035 A 0.35" "A057 A 0.57"; do
  set -- $spec
  $PY -W ignore g3_pycma.py p4_$1 $2 $3 60 9 0,20 - 0.5 >> g3/chain4.log 2>&1
  echo "done $1 $(date +%H:%M)" >> g3/chain4.log; rm -rf g3/tmp/*; df -h ~ | tail -1 >> g3/chain4.log
done
echo G3_CHAIN4_EXIT >> g3/chain4.log
EOF
scp -q -i "$K" /tmp/g3c4.sh $M:claude_stab/obj5/g3c4.sh
ssh -T -i "$K" $M "tmux new -d -s claude_gfour 'bash \$HOME/claude_stab/obj5/g3c4.sh'; tmux ls | grep claude"
