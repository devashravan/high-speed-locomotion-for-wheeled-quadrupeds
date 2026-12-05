#!/usr/bin/env bash
# Check a training checkpoint on the day-1 screen cells (same seeds as m36b's d1A -> paired).
# Usage: bash m37_check.sh <run name> <iter> [factors] [cmds] [jobs]
RUN=$1; IT=$2; F=${3:-nominal,miss2,tick2,drift100,kp1.2,osf1,real}; CM=${4:-6.5,7.0}; J=${5:-20}
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
D=$(ls -d $R/*_$RUN | tail -1)
P=$H/ckpt/pkg_${RUN}_$IT
mkdir -p $P
until [ -f $D/model_${IT}_jit.pt ]; do sleep 30; done
sleep 20
cp $D/model_${IT}_jit.pt $P/final.pt
cp $H/ckpt/pkg_m36b_6997/deploy.yaml $P/deploy.yaml
cd $H/obj5
HW_PKG=pkg_${RUN}_$IT ~/venvs/dhav/bin/python -W ignore hw2_sweep.py ${RUN}_$IT $CM 12 $J $F dash,push,brake,un4 34 > hw2/${RUN}_$IT.out 2>&1
echo CHECK_EXIT >> hw2/${RUN}_$IT.out
