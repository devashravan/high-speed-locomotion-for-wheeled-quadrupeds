#!/usr/bin/env bash
# TQW0 (26 Nov, ChatGPT Round 102 step 1, the team lead "Yes, start step 1"): wheel-target treatments, no training.
# Policies: TQS2 @800 (6.57 m/s) and clone @718 (6.65). Variants: W0 raw, W1 fixed 40 rad/s cap, W2 state-dependent
# wheel torque projection at 95 %, W3 at 90 % (wheels only; legs untouched).
# Outputs -> speed/tqw0.txt: 100 m dash cap 7 (6 seeds) + gait audit; the team lead's eval requested-torque table at 6 / 7
# (all 16 joints, long stretches); joint power audit at 7.0 (wheel / leg driving and braking power).
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/tqw0.txt
rm -rf evalhs/scripts; tar xzf evalhs.tgz -C evalhs; cp over95_table.py evalhs/
mk() {  # mk <label> <src pkg dir> <mode>
  P=$C/pkg_$1; mkdir -p $P; rm -rf $P/params; cp -r $2/params $P/
  case $3 in
    w40) $PY tools/wheel_gov.py $2/model_jit.pt $P/model_jit.pt clip 40 > /dev/null ;;
    p95) $PY tools/gov95.py $2/model_jit.pt $P/model_jit.pt 0.05 measured wheels > /dev/null ;;
    p90) $PY tools/gov95.py $2/model_jit.pt $P/model_jit.pt 0.10 measured wheels > /dev/null ;;
  esac
}
A=$C/pkg_tqs2_800_c70; B=$C/pkg_r3d0b_718_c70
for m in w40 p95 p90; do mk tqs2_$m $A $m; mk clone_$m $B $m; done
echo "=== 100 m dash cap 7" > $OUT
$PY tools/s0_eval.py speed/tqw0 tqs2=$A/model_jit.pt tqs2_w40=$C/pkg_tqs2_w40/model_jit.pt \
  tqs2_p95=$C/pkg_tqs2_p95/model_jit.pt tqs2_p90=$C/pkg_tqs2_p90/model_jit.pt clone_w40=$C/pkg_clone_w40/model_jit.pt \
  clone_p95=$C/pkg_clone_p95/model_jit.pt clone_p90=$C/pkg_clone_p90/model_jit.pt >> $OUT 2>&1
echo "(clone raw: 6.65 / 16.40)" >> $OUT
PYTHONPATH=$PWD $PY tools/gait_audit.py speed/tqw0 tqs2 tqs2_w40 tqs2_p95 tqs2_p90 clone_w40 clone_p95 clone_p90 >> $OUT 2>&1
echo "=== requested torque >= 95 % (measured legs), all 16 joints, long stretches" >> $OUT
for L in tqs2_800 tqs2_w40 tqs2_p95 tqs2_p90 clone_p95 clone_p90; do
  case $L in tqs2_800) J=$A/model_jit.pt ;; *) J=$C/pkg_$L/model_jit.pt ;; esac
  bash evalhs/run_hs.sh tqw0_$L $J 6.0 7.0 &
done
wait
$PY evalhs/over95_table.py speed/hs_measured tqw0_tqs2_800 tqw0_tqs2_w40 tqw0_tqs2_p95 tqw0_tqs2_p90 tqw0_clone_p95 \
  tqw0_clone_p90 >> $OUT 2>&1
echo "=== joint power audit at 7.0" >> $OUT
$PY tools/joint_audit.py speed/tqw0_ja 7.0 tqs2=$A/model_jit.pt tqs2_p95=$C/pkg_tqs2_p95/model_jit.pt \
  tqs2_p90=$C/pkg_tqs2_p90/model_jit.pt >> $OUT 2>&1
echo TQW0_DONE >> $OUT
