#!/usr/bin/env bash
# Mars (CPU): tools/h_ablate.sh for more checkpoints, each packaged at the 6.0 forward limit of Stab2-250's
# deploy.yaml. Usage: hab2.sh <tmux session to wait for, or -> <run>:<label> ...     e.g. measfast:50 measstab2:174
H=$HOME/claude_stab; cd $H
W="$1"; shift
if [ "$W" != "-" ]; then while tmux has-session -t "$W" 2>/dev/null; do sleep 10; done; fi
REF=$H/ckpt/pkg_stab2_250_cap6
for item in "$@"; do
  RUN=${item%%:*}; N=${item#*:}
  R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RUN | tail -1)
  P=$H/ckpt/pkg_${RUN}_${N}_cap6
  mkdir -p $P && cp $R/model_${N}_jit.pt $P/ && rm -rf $P/params && cp -r $REF/params $P/
  bash tools/h_ablate.sh ${RUN}_$N $P/model_${N}_jit.pt ${HAB_JOBS:-10} > $H/speed/hab_${RUN}_$N.log 2>&1
done
echo "HAB2_DONE $*" >> $H/speed/hab2.done
