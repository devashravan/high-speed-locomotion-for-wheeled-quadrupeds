#!/usr/bin/env bash
# Mars (CPU): measured-law team sweeps of several checkpoints of one run, all at the 6.0 forward limit of the
# Stab2-250 package (a run's own deploy.yaml export says 9.0; the sweep takes its speeds from that file).
# Question (24 Nov): the drifted control (MeasFast 174) passes 92 / 114 against Stab2-250's 82 / 114 on the measured
# law (no more wheel-to-wheel brushes on 10 cm steps), but is 0.7 s slower over 100 m. Where between is the best?
# Usage: sweep3.sh <run> "<labels>" [groups, default A,C,E,G,H] [jobs, default 12] [tmux session to wait for]
H=$HOME/claude_stab; cd $H
RUN="$1"; LIST="$2"; G="${3:-A,C,E,G,H}"; J="${4:-12}"; W="${5:-}"
if [ -n "$W" ]; then while tmux has-session -t "$W" 2>/dev/null; do sleep 10; done; fi
R=$(ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RUN | tail -1)
REF=$H/ckpt/pkg_stab2_250_cap6
for N in $LIST; do
  P=$H/ckpt/pkg_${RUN}_${N}_cap6
  mkdir -p $P && cp $R/model_${N}_jit.pt $P/ && rm -rf $P/params && cp -r $REF/params $P/
  LAW=measured bash tools/deva_sweep.sh ${RUN}_$N $P/model_${N}_jit.pt $J $G
done
echo "SWEEP3_DONE $RUN $LIST" >> $H/speed/sweep3.done
