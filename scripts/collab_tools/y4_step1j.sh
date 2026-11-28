#!/usr/bin/env bash
# Objective A step 1j (27 Nov, no training): which declared cap? raw YS3-620 and the sprint-gated wrapper s15
# (brake 0.05,0.15,0.30,0.02,15, rear thigh +0.03 / calf -0.08, gate 5.0 -> 6.0) at declared caps 6.25 / 6.5 / 6.75
# (eval-only deploy copies; cap 7.0 and 6.0 are already measured).
# Evals per cap: 100 m dash at the cap (6 seeds: peak, held = tracking at max command); stop_eval dash + pushes with
# derating off / STRONG; battery group E (obstacles) x 3 noise seeds + self-contact pairs at cap 6.5 only.
# -> speed/y4_step1j.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/y4_step1j.txt; T=y4j
: > $OUT
A=""
for cap in 6.25 6.5 6.75; do
  t=$(echo $cap | tr -d .)
  for v in raw s15; do
    case $v in raw) SRC=$C/pkg_ys3_c70 ;; s15) SRC=$C/pkg_y4_s15 ;; esac
    P=$C/pkg_y4_${v}_c$t; mkdir -p $P; rm -rf $P/params; cp -r $SRC/params $P/; cp $SRC/model_jit.pt $P/
    sed -i "/lin_vel_x:/,/lin_vel_y:/ s/- 7.0/- $cap/" $P/params/deploy.yaml
    grep -A2 "lin_vel_x:" $P/params/deploy.yaml | tail -1 | grep -q "$cap" || { echo "CAP EDIT FAILED $P" >> $OUT; exit 1; }
    A="$A ${v}_c$t=$P/model_jit.pt"
  done
done
rm -rf speed/${T}_s0 speed/${T}_stops
echo "=== $(date +%H:%M) 100 m dash at the declared cap (6 seeds). cap 7.0: raw 5.99 held / 6.08 peak, s15 6.03 / 6.16" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,push3 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "=== $(date +%H:%M) battery group E (obstacles) at cap 6.5, noise seeds 0-2" >> $OUT
one() { for ns in 0 1 2; do XARGS="--obs-noise 1 --noise-seed $ns" LAW=measured bash tools/deva_sweep.sh y4j_$1_n$ns $2 10 E; done; }
one raw65 $C/pkg_y4_raw_c65/model_jit.pt & one s1565 $C/pkg_y4_s15_c65/model_jit.pt & wait
for v in raw65 s1565; do for ns in 0 1 2; do
  $PY tools/sweep93.py speed/deva_sweep y4j_${v}_n${ns}_measured 2>&1 | head -2 >> $OUT
  $PY tools/selfcol_pairs.py speed/deva_sweep/y4j_${v}_n${ns}_measured 2>&1 | tail -1 >> $OUT
done; done
echo "Y4_STEP1J_DONE $(date +%H:%M)" >> $OUT
df -h ~ | tail -1 >> $OUT
