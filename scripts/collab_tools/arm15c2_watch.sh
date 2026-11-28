#!/usr/bin/env bash
# Mars: arm 15c2 gates (ChatGPT round 8b). Resumed from arm 15b @250 (launch 3 / uneven 1), checkpoints every 5 updates.
# (1) Promotion checks: the first checkpoint at/after the launch L3->L4 and the uneven L1->L2 promotion gets the 18 group E
#     cases at once (the transitions that preceded 15b @298's regression), plus self-collision body pairs (selfcol_pairs.py).
# (2) Labels 275 / 325: levels, group D + group E, payload gate with line hold, launch line, entry speed.
#     Labels 300 / 349: the same with the full 93 cases instead of D + E.
# Log: ~/claude_stab/speed/arm15c2_gate.txt (mirrored).
set -u
H=$HOME/claude_stab; S=$H/speed; PY=$HOME/venvs/dhav/bin/python; LOG=$S/arm15c2_gate.txt; touch $LOG
cd $H
TAGS="Curriculum/a15_levels/launch_level,Curriculum/a15_levels/uneven_level,Curriculum/a15_levels/uneven_success,Curriculum/a15_levels/uneven_top_success,Episode_Termination/a15_lane_exit,Episode_Termination/fell_over"
run_dir() { ls -d $H/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_arm15c2 2>/dev/null | tail -1; }
pkg() {  # $1 = label -> package dir
  local R=$(run_dir) P=$H/ckpt/pkg_arm15c2_$1_cap6
  mkdir -p $P; cp $R/model_$1_jit.pt $R/model_$1.pt $P/; cp -r $H/ckpt/pkg_stab2_250_cap6/params $P/; echo $P
}
first_step() {  # $1 = column (2 launch, 3 uneven), $2 = level -> first logged step at that level, or empty
  $PY tools/tb_raw.py $(run_dir) "Curriculum/a15_levels/launch_level,Curriculum/a15_levels/uneven_level" $(seq -s, 250 349) 2>/dev/null \
    | awk -v c=$1 -v l=$2 'NR>1 && $c != "-" && $c+0 >= l {print $1; exit}'
}
declare -A DONE_PROMO
gate_promo() {  # $1 = name, $2 = column, $3 = level
  [ -n "${DONE_PROMO[$1]:-}" ] && return
  local st=$(first_step $2 $3); [ -z "$st" ] && return
  local N=$(( (st + 4) / 5 * 5 )); local R=$(run_dir)
  [ -f "$R/model_${N}_jit.pt" ] || return
  DONE_PROMO[$1]=1; local P=$(pkg $N)
  { echo "=== $(date +%H:%M) arm15c2 promotion $1 at step $st -> checkpoint $N"
    LAW=measured bash tools/deva_sweep.sh arm15c2_${N}E $P/model_${N}_jit.pt 4 E
    $PY tools/sweep93.py speed/deva_sweep arm15c2_${N}E_measured | head -2
    $PY tools/selfcol_pairs.py speed/deva_sweep/arm15c2_${N}E_measured; } >> $LOG 2>&1
}
for N in 275 300 325 349; do
  while true; do
    gate_promo launch 2 4
    gate_promo uneven 3 2
    R=$(run_dir)
    [ -n "$R" ] && [ -f "$R/model_${N}_jit.pt" ] && break
    if grep -q "arm15c2 exit" $H/arm15c2.log 2>/dev/null && [ ! -f "$R/model_${N}_jit.pt" ]; then echo "A15C2_DONE (no checkpoint $N)" >> $LOG; exit 0; fi
    sleep 20
  done
  sleep 5
  P=$(pkg $N); L=arm15c2_$N
  { echo "=== $(date +%H:%M) arm15c2 label $N"
    $PY tools/tb_raw.py $R "$TAGS" $N 2>&1 | tail -2
    case $N in
      300|349) LAW=measured bash tools/deva_sweep.sh $L $P/model_${N}_jit.pt 4
               $PY tools/sweep93.py speed/deva_sweep ${L}_measured | head -2
               $PY tools/selfcol_pairs.py speed/deva_sweep/${L}_measured;;
      *)       LAW=measured bash tools/deva_sweep.sh ${L}DE $P/model_${N}_jit.pt 4 D,E
               $PY tools/sweep93.py speed/deva_sweep ${L}DE_measured | head -2
               $PY tools/selfcol_pairs.py speed/deva_sweep/${L}DE_measured;;
    esac
    $PY scripts/arm8_gate.py $P/model_${N}_jit.pt $S/a15c2g_$N --payload-adaptive --heading-hold line --jobs 4 --seeds 0 1 2 3 4 5 6 7 8 9
    $PY tools/launch_line.py $S/a15c2g_$N/dash
    $PY tools/entry_speed.py $S/a15c2g_$N
    $PY tools/arm10_curves.py $R $N | tail -2; } >> $LOG 2>&1
done
gate_promo launch 2 4; gate_promo uneven 3 2
echo A15C2_DONE >> $LOG
