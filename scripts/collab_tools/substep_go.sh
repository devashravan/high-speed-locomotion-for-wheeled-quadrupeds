#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh substep_eval.py substep_runs.sh substep_ana.py > /dev/null
# smoke: one short run through the wrapper, then the analysis on it
bash mars_cmd.sh 'cd claude_stab/rith; O=../speed/substep_smoke; rm -rf $O; XT_EVAL_WHEEL_LOG=1 CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$PWD OMP_NUM_THREADS=1 MUJOCO_GL=egl ~/venvs/dhav/bin/python ../tools/substep_eval.py --policy ../ckpt/pkg_b1d_1076_c70/model_jit.pt --name c --out $O/P__cFL__bars__s4 --distance 100 --heading-hold line --leg-curve measured --no-plot --seed 4 --noise-seed 4 --terrain bars --terrain-height 0.10 --obs-noise 1 --cmd-vel max 0 0 --payload-kg 10 --com-shift 0.07 0.07 0.14 2>&1 | grep -i "substep\|error\|Traceback" | head; cd ..; ~/venvs/dhav/bin/python tools/substep_ana.py speed/substep_smoke speed/c1p_b1d_1076 2>&1 | tail -20'
