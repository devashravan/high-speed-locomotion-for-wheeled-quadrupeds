#!/usr/bin/env bash
# Laptop: teacher JIT parity (laptop CPU reference -> Mars GPU) + m35 smoke on Mars (after the mid-command screen).
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
"$PY" -W ignore jit_parity.py pk/rt3q10/final.pt rt3q10
scp -q -i "$K" rt3q10_ref.npy patch_m35.py patch_m35b.py m35_setup.sh jit_parity.py $M:claude_stab/obj5/
cat > /tmp/m35smoke.sh <<'EOF'
#!/usr/bin/env bash
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python
cd $H/obj5
until grep -q MIDCMD_EXIT midcmd.log 2>/dev/null; do sleep 20; done
$PY -W ignore jit_parity.py $H/ckpt/pkg_rt3q10/final.pt rt3q10 cuda > m35parity.txt 2>&1
cd $H/m16p
mkdir -p checkpoints/m34
cp -n logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_12-09-39_m34/model_6399.pt checkpoints/m34/model_6399.pt
md5sum logs/him_rsl_rl/mjlab/dhav1w/highspeed/2026-12-04_12-09-39_m34/model_6399.pt checkpoints/m34/model_6399.pt >> $H/obj5/m35parity.txt
bash $H/obj5/m35_setup.sh smoke checkpoints/m34/model_6399.pt $H/ckpt/pkg_rt3q10/final.pt "random_rough:9,obstacles:8" 300 3.0 > $H/obj5/m35smoke_out.txt 2>&1
echo M35SMOKE_DONE >> $H/obj5/m35smoke_out.txt
EOF
scp -q -i "$K" /tmp/m35smoke.sh $M:claude_stab/obj5/m35smoke.sh
ssh -T -i "$K" $M "tmux new -d -s claude_m35smk 'bash \$HOME/claude_stab/obj5/m35smoke.sh'; tmux ls | grep claude; tail -2 claude_stab/obj5/midcmd.log"
