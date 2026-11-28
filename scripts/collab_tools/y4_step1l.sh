#!/usr/bin/env bash
# Objective A step 1l (27 Nov, no training): survivors of 1k + a few stronger front shifts, with Codex's stop rule.
# Base as 1k (rear thigh +0.03 / rear calf -0.08, gate 5.0 -> 6.0 on the whole wrapper, brake 0.05,0.15,0.30,0.02,B).
#   f8c5b25, f5c5b25 (survivors) + f10c5b25, f12c5b25, f8c5b30, f10c5b30, f8c8b25 (front thigh +0.10 / +0.12, B 30, front calf -0.08)
# Evals: dash at cap 7 and at cap 6.5 (6 seeds, per-seed peak min); stop_eval dash / 10 kg / pushes / uneven 8 cm / mixed
# course with derating off / STRONG (0.05 rad, kp x0.1), at cap 7. -> speed/y4_step1l.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1l.txt; T=y4l
B=$C/pkg_ys3_c70
: > $OUT
G=""
mk() {  # mk <label> <front thigh> <front calf> <B>
  P=$C/pkg_y4_$1; mkdir -p $P; rm -rf $P/params $P/model_jit.pt; cp -r $B/params $P/
  $PY tools/gov95.py $B/model_jit.pt $P/model_jit.pt 0.10 measured none 0 0 0.05,0.15,0.30,0.02,$4 \
    0.03,-0.08,$2,$3 5.0,6.0,all > /dev/null
  [ -f $P/model_jit.pt ] || { echo "BUILD FAILED $1" >> $OUT; exit 1; }
  Q=$C/pkg_y4_$1_c65; mkdir -p $Q; rm -rf $Q/params; cp -r $P/params $Q/; cp $P/model_jit.pt $Q/
  sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 7.0/- 6.5/" $Q/params/deploy.yaml
  G="$G $1"
}
mk f8c5b25 0.08 -0.05 25
mk f5c5b25 0.05 -0.05 25
mk f10c5b25 0.10 -0.05 25
mk f12c5b25 0.12 -0.05 25
mk f8c5b30 0.08 -0.05 30
mk f10c5b30 0.10 -0.05 30
mk f8c8b25 0.08 -0.08 25
A=""; A65=""; for v in $G; do A="$A $v=$C/pkg_y4_$v/model_jit.pt"; A65="$A65 ${v}_c65=$C/pkg_y4_${v}_c65/model_jit.pt"; done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash, cap 7 then cap 6.5 (6 seeds). Reference cap 7: raw 5.99 held / 6.08 peak; s15 6.03 / 6.16" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A $A65 2>/dev/null >> $OUT
echo "--- per-seed peaks" >> $OUT
$PY tools/peak_seeds.py speed/${T}_s0 $G $(for v in $G; do echo -n "${v}_c65 "; done) >> $OUT 2>&1
echo "=== $(date +%H:%M) stop check at cap 7: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,dash10,push3,uneven8,mixed XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "Y4_STEP1L_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
