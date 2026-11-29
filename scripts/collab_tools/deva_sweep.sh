#!/usr/bin/env bash
# Mars: the problem-statement scenario sweep of branch deva-split-arch (scripts/eval_scenario_dhav1w.sh, groups
# A-H, 114 runs, pass / fail by scripts/_sweep_summary.py).
#   LAW=linear (default): the branch as cloned to ~/claude_stab/deva, unmodified. Its evaluator has the official
#     linear leg law only. This is the number to report as "the team's eval script".
#   LAW=measured: the SAME sweep script and summary, run from teammate A's evaluator tree (~/claude_stab/rith), which
#     is the same simulator plus `--leg-curve measured` (the judge's dyno curve). A proxy, labelled as such.
# Usage: [LAW=measured] deva_sweep.sh <label> <policy_jit.pt> [jobs] [groups]
# Out: ~/claude_stab/speed/deva_sweep/<label>[_measured]/summary.md
H=$HOME/claude_stab
LAW=${LAW:-linear}
J="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"
export PY=$HOME/venvs/dhav/bin/python MUJOCO_GL=egl PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1
if [ "$LAW" = "measured" ]; then
  cp $H/deva/scripts/eval_scenario_dhav1w.sh $H/deva/scripts/_sweep_summary.py $H/rith/scripts/
  cd $H/rith; TAG=$1_measured; EXTRA="--leg-curve measured --no-plot"
else
  cd $H/deva; TAG=$1; EXTRA="--no-plot"
fi
# XARGS = extra evaluator arguments for every case, e.g. XARGS="--obs-noise 1 --noise-seed 2" (gate_final.sh's battery
# seeds). 28 Nov: the copy on Mars had lost this line, so the 27 Nov evening batteries ran noise-free (obs_noise 0.0).
EXTRA="$EXTRA ${XARGS:-}"
mkdir -p $H/speed/deva_sweep
bash scripts/eval_scenario_dhav1w.sh "$J" --seeds 3 --jobs ${3:-20} --groups ${4:-A,B,C,D,E,F,G,H} \
  --out $H/speed/deva_sweep/$TAG -- $EXTRA > $H/speed/deva_sweep_$TAG.log 2>&1
echo "DEVA_SWEEP_DONE $TAG" >> $H/speed/deva_sweep_$TAG.log
