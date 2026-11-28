#!/usr/bin/env bash
# Local chain (28 Nov, posture): teacher with the pitch feedback capped at 0.03. 1) later switch-on (wheel-speed gate)
# and a tighter cap, dash + posture (psearch b9); 2) full check (t_gate.sh) of em3w = cap 0.03 with gate 30 -> 36.
cd "D:/inter iit/collab/tools"
B="gate=5:6,ft=0.03,fc=-0.18,fh=0.02,rh=0.02,fw=1,rw=1,wcap=38.8:39.8,kpf=3,dead=0.017,rt=-0.01,rc=0.0125"
bash psearch.sh b9 "em3w@$B,wg=30:36,emax=0.03" "em3x@$B,wg=32:37,emax=0.03" "em2@$B,wg=28:34,emax=0.02" "em2w@$B,wg=30:36,emax=0.02"
grep -a "^F__lat0" ps_b9.txt | cut -c1-240
bash t_gate.sh em3w
echo POST_STEP4_DONE
