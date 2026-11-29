#!/usr/bin/env bash
# Y4 step 1 (ChatGPT Round 104, the team lead "Yes, start step 1"): no-training wrappers on YS3-620 at cap 7.0.
#   W0 90 % wheel projection | W1 W0 + speed fade from 39.0 | W2 fade from 38.5 | W3 85 % projection
#   K1 / K2 / K3 calf target <= -0.94 / -0.98 / -1.02 on raw YS3 (mode none) and on W1
# Evals: 100 m dash cap 7 (s0_eval, 6 seeds), stop_eval (dash empty / 10 kg / turn x derating off / on, 6 seeds),
# requested torque per joint at cmd 6 / 7 (the team lead's eval). -> speed/y4_step1.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1.txt
B=$C/pkg_ys3_c70
mk() {  # mk <label> <margin> <mode> <fade f0> <calf qmax>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt $2 measured $3 $4 $5 > /dev/null || echo "BUILD FAILED $1"
}
mk w0 0.10 wheels 0 0
mk w1 0.10 wheels 39.0 0
mk w2 0.10 wheels 38.5 0
mk w3 0.15 wheels 0 0
mk k1 0.10 none 0 -0.94
mk k2 0.10 none 0 -0.98
mk k3 0.10 none 0 -1.02
mk w1k1 0.10 wheels 39.0 -0.94
mk w1k2 0.10 wheels 39.0 -0.98
mk w1k3 0.10 wheels 39.0 -1.02
L="w0 w1 w2 w3 k1 k2 k3 w1k1 w1k2 w1k3"
A="raw=$B/model_jit.pt"; for v in $L; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; done
echo "=== $(date +%H:%M) 100 m dash cap 7 (6 seeds)" > $OUT
$PY tools/s0_eval.py speed/y4_s0 $A >> $OUT 2>&1
echo "=== $(date +%H:%M) stop check (derating off / on)" >> $OUT
$PY tools/stop_eval.py speed/y4_stops $A >> $OUT 2>&1
echo "=== $(date +%H:%M) requested torque >= 95 % per joint, cmd 6 / 7" >> $OUT
for v in raw $L; do
  case $v in raw) J=$B/model_jit.pt ;; *) J=$C/pkg_y4_$v/model_jit.pt ;; esac
  bash evalhs/run_hs.sh y4_$v $J 6.0 7.0 &
  [ $(jobs -r | wc -l) -ge 6 ] && wait -n
done
wait
$PY evalhs/over95_table.py speed/hs_measured $(for v in raw $L; do echo -n "y4_$v "; done) 2>&1 \
  | grep -E "==|calf|thigh|wheel" >> $OUT
echo "Y4_STEP1_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
