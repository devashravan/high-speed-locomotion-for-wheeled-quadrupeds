#!/usr/bin/env bash
# Codex 109 step 1 (27 Nov, no training): do the faster non-flying relatives ride the knee stop too?
# W2A (cap 7), Arm20g @395 (cap 7), W3A (cap 7), W3B @587 (cap 7); reference raw YS3 cap 7 is in y4_step1a/1d.
# Evals: 100 m dash (6 seeds, peak / held); stop_eval dash / 10 kg / 3 pushes / uneven 8 cm with derating off / STRONG
# (0.05 rad, kp x0.1); knee phase at cmd 7.0 (one logged seed). -> speed/donor_audit.txt
cd $HOME/claude_stab; PY=$HOME/venvs/dhav/bin/python; C=$PWD/ckpt; OUT=speed/donor_audit.txt; T=don
: > $OUT
A=""
for P in capup_w2a_c70 a20g_c70 capup_w3a_c70 w3b_587_c70; do
  J=$(ls $C/pkg_$P/*.pt 2>/dev/null | grep jit | head -1)
  [ -n "$J" ] && A="$A ${P%_c70}=$J" || echo "MISSING $P" >> $OUT
done
echo "policies:$A" >> $OUT
rm -rf speed/${T}_s0 speed/${T}_stops speed/${T}_ja
echo "=== $(date +%H:%M) 100 m dash cap 7 (6 seeds). Reference: raw YS3 5.99 held / 6.08 peak" >> $OUT
$PY tools/s0_eval.py speed/${T}_s0 $A 2>/dev/null >> $OUT
echo "=== $(date +%H:%M) stop check: derating off / STRONG (0.05 rad, kp x 0.1)" >> $OUT
XT_CASES=dash0,dash10,push3,uneven8 XT_DER_M=0.05 XT_DER_KP=0.1 XT_JOBS=24 \
  $PY tools/stop_eval.py speed/${T}_stops $A 2>/dev/null | grep -E " (off|on ) \|" | awk -F'|' '{print $1 "|" $2 "|" $3 "|" $4 "|" $7}' >> $OUT
echo "=== $(date +%H:%M) knee phase at cmd 7.0" >> $OUT
XT_EVAL_WHEEL_LOG=1 $PY tools/joint_audit.py speed/${T}_ja 7.0 $A > /dev/null 2>&1
$PY tools/knee_phase.py "speed/${T}_ja/*_s0" 2>/dev/null >> $OUT
echo "DONOR_AUDIT_DONE $(date +%H:%M)" >> $OUT
