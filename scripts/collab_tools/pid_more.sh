#!/usr/bin/env bash
# After the pid_a test: build + sweep the static calibration map (cal) and two gentler PI settings with a 0.5 s fade-in
# (pid_b moderate KP 0.25 KI 0.35, pid_c conservative KP 0.15 KI 0.20); battery x 3 seeds for cal. -> speed/pid_gate.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; LOG=speed/pid_gate.txt; S=ckpt/pkg_a20g_c55
until grep -q "PID_DONE pid_a" $LOG 2>/dev/null; do sleep 30; done
mk() { mkdir -p ckpt/pkg_a20g_$1; cp -r $S/params ckpt/pkg_a20g_$1/; }
mk cal; $PY tools/cal_wrap.py $S/model_395_jit.pt ckpt/pkg_a20g_cal/model_395_jit.pt >> $LOG 2>&1
mk pid_b; $PY tools/pid_wrap.py $S/model_395_jit.pt ckpt/pkg_a20g_pid_b/model_395_jit.pt 0.25 0.35 2.0 5.5 >> $LOG 2>&1
mk pid_c; $PY tools/pid_wrap.py $S/model_395_jit.pt ckpt/pkg_a20g_pid_c/model_395_jit.pt 0.15 0.20 2.0 5.5 >> $LOG 2>&1
for L in cal pid_b pid_c; do
  { echo "=== $(date +%H:%M) $L sweep"; $PY tools/speed_sweep.py speed/s0_sweep $L=$HOME/claude_stab/ckpt/pkg_a20g_$L/model_395_jit.pt; } >> $LOG 2>&1
done
for ns in 0 1 2; do
  XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh cal_c55_n$ns $HOME/claude_stab/ckpt/pkg_a20g_cal/model_395_jit.pt 6
  { $PY tools/sweep93.py speed/deva_sweep cal_c55_n${ns}_measured | head -1; $PY tools/selfcol_pairs.py speed/deva_sweep/cal_c55_n${ns}_measured | tail -1; } >> $LOG 2>&1
done
echo PID_MORE_DONE >> $LOG
