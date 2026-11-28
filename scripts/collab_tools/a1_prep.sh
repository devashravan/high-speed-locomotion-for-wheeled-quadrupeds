#!/usr/bin/env bash
# Mars: apply the ObjA1 patch to the training tree, check label / wrapper parity, then a 3-update smoke on 1024 envs.
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt
cp xterra_loco/mjlab/rl/relabel_bc.py /tmp/claude_relabel_bc.pre_a1.py
$PY tools/patch_obja1.py $PWD/xterra_loco/mjlab
echo "--- parity (s15)"
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=-1 $PY tools/kg_parity.py $C/pkg_ys3_c70/model_jit.pt $C/pkg_y4_s15/model_jit.pt \
  0.05,0.15,0.30,0.02,15 0.03,-0.08,0,0 5.0,6.0 2>&1 | tail -3
echo "--- parity (f8c5b30, with front offsets)"
PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=-1 $PY tools/kg_parity.py $C/pkg_ys3_c70/model_jit.pt $C/pkg_y4_f8c5b30/model_jit.pt \
  0.05,0.15,0.30,0.02,30 0.03,-0.08,0.08,-0.05 5.0,6.0 2>&1 | tail -3
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv,noheader
[ "${1:-}" = "smoke" ] || exit 0
echo "--- smoke: 3 updates, 1024 envs"
timeout 900 bash tools/a1_run.sh 3 1024 a1smoke
grep -m1 -A25 Traceback a1smoke.log
grep -E "kg_|Learning iteration|exit" a1smoke.log | tail -12
rm -rf logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1smoke
