#!/usr/bin/env bash
# Local: true physics-rate duty (share of TIME the requested torque is >= 95 % / >= 98.5 % of the limit), longest
# >= 98.5 % burst and torque RMS, with the updated evalhs copy, for named packages on Mars at commands 5 / 6 / 7.
# Usage: p3_duty.sh <out name> <label>=<package dir under ckpt> [...]      -> tools/<out name>.txt
cd "D:/inter iit/collab/tools"
OUT=${1:?out}; shift
SPEC="$*"
bash mars_cmd.sh "cd claude_stab; SPEC='$SPEC';"' C=$PWD/ckpt; LAB=""; n=0; for V in $SPEC; do L=du_${V%%=*}; P=${V#*=}; rm -rf speed/hs_measured/$L speed/hs_measured/$L.log; bash evalhs/run_hs.sh $L $C/$P/model_jit.pt 5.0 6.0 7.0 & LAB="$LAB $L"; n=$((n+1)); [ $((n % 5)) -eq 0 ] && wait; done; wait; for L in $LAB; do tail -1 speed/hs_measured/$L.log; done; ~/venvs/dhav/bin/python evalhs/over95_table.py speed/hs_measured $LAB; for L in $LAB; do rm -rf speed/hs_measured/$L; done' > $OUT.txt 2>&1
grep -a "exit\|^==\|DUTY" $OUT.txt | sed -e "s/applied>=95.*REQUESTED/REQ(tick)/" -e "s/u_req p99.*DUTY/DUTY/" | cut -c1-170
