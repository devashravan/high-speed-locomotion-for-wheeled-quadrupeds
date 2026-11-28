#!/usr/bin/env bash
# Mars side (28 Nov): MID / LOW speed posture wrapper search on the working base p1 @2080, NO TRAINING. For each
# variant "<label>@<pwrap spec>": build ckpt/pkg_ms_<label>, then straight runs from standing (10 s, 3 noise seeds,
# measured leg law, sensor noise on) at the commands XT_MS_CMDS (default "2 3 3.5 4 4.5 5") and the posture table
# (tools/posture_audit.py: speed, launch dip, running pitch, wheel vs hip, spacing, tracks, hips, gap).
# Usage: msearch.sh <batch> <label>@<spec> [...]   ("id@" = p1 @2080)     Out: speed/ms_<batch>.txt  (tmux claude_ms)
set -u
H=$HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; cd $H
B=${1:?batch}; shift
OUT=$H/speed/ms_$B.txt; : > $OUT
while tmux has-session -t =claude_v3 2>/dev/null || tmux has-session -t =claude_ps 2>/dev/null || tmux has-session -t =claude_d12 2>/dev/null || pgrep -f "eval_(scenario|policy)_dhav1w[.]py" > /dev/null; do sleep 10; done
[ "$(df -Pm / | awk 'NR==2 {print $4}')" -ge 600 ] || { echo "MS_FAIL disk low" >> $OUT; exit 1; }
C=$H/ckpt; S=$C/${XT_MS_BASE:-pkg_p1_2080_c70}; echo "base $S" >> $OUT; rm -rf speed/ms; mkdir -p speed/ms; J=speed/ms/jobs.txt; : > $J
for V in "$@"; do
  L=ms_${V%%@*}; SPEC=${V#*@}; P=$C/pkg_$L; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/
  # "specA+specB" = two nested wrappers (two command bands): A around the base, then B around A
  IN=$S/model_jit.pt; k=0
  IFS='+' read -ra STAGES <<< "${SPEC:-}"; [ ${#STAGES[@]} -ge 1 ] || STAGES=("")
  for ST in "${STAGES[@]}"; do
    k=$((k+1)); $PY -W ignore tools/pwrap.py $IN $P/stage$k.pt "$ST" > /dev/null 2>> $OUT || { echo "MS_FAIL build $L" >> $OUT; exit 1; }
    IN=$P/stage$k.pt
  done
  cp $IN $P/model_jit.pt
  for c in ${XT_MS_CMDS:-2 3 3.5 4 4.5 5}; do for s in 0 1 2; do
    echo "$L $P/model_jit.pt T__c$c $s --cmd-vel $c 0 0" >> $J
  done; done
done
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 PYTHONUTF8=1 P1_DIR=speed/ms
( cd rith && xargs -P 14 -L 1 bash $H/tools/p1_one.sh < $H/$J )
echo "runs with metrics: $(find speed/ms -name metrics.json | wc -l) of $(wc -l < $J)" >> $OUT
$PY -W ignore tools/posture_audit.py speed/ms >> $OUT 2>&1
rm -rf speed/ms
for V in "$@"; do rm -rf $C/pkg_ms_${V%%@*}; done
df -Pm / | awk 'NR==2 {print $4 " MB free"}' >> $OUT
echo "MS_DONE $(date +%H:%M)" >> $OUT
