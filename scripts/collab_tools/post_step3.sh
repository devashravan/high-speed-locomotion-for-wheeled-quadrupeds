#!/usr/bin/env bash
# Local chain (28 Nov, posture): capped pitch feedback. 1) dash + posture of the capped variants (psearch b8),
# 2) obstacle group on SIX noise seeds for the three candidates (two seeds were too noisy to rank them).
cd "D:/inter iit/collab/tools"
BASE="gate=5:6,wg=28:34,ft=0.03,fc=-0.18,fh=0.02,rh=0.02,fw=1,rw=1,wcap=38.8:39.8"
PF="kpf=3,dead=0.017,rt=-0.01,rc=0.0125"
bash psearch.sh b8 "em3@$BASE,$PF,emax=0.03" "em8@$BASE,$PF,emax=0.08" "nopf@$BASE" "st@$BASE,rt=-0.03,rc=0.0375" "em3k5@$BASE,kpf=5,dead=0.017,rt=-0.01,rc=0.0125,emax=0.03" "em5@$BASE,$PF,emax=0.05"
XT_SEEDS="0 1 2 3 4 5" bash egrp.sh x3 "em3@$BASE,$PF,emax=0.03" "em8@$BASE,$PF,emax=0.08" "nopf@$BASE"
echo POST_STEP3_DONE
