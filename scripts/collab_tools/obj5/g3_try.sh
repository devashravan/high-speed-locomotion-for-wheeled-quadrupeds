#!/usr/bin/env bash
# Laptop: one gear-3 takeover dash. Usage: bash g3_try.sh <cfg name in g3/> <W> <latency ms> <seed>
# m36b launches, the g3 pattern takes over at speed; output rt_runs/g3_<cfg>/subon_w<W>_l<L>_s<seed>/
cd "/d/inter iit/collab/obj5"
C=$1; W=$2; L=$3; S=$4
source rt_run.sh
mkdir -p pk/g3_$C; cp pk/m36b_6997/final.pt pk/m36b_6997/deploy.yaml pk/g3_$C/ 2>/dev/null
export XT_G3="D:/inter iit/collab/obj5/g3/$C.json"
run subon g3_$C $W $L $S
grep -h "\[g3\]" rt_runs/g3_$C/subon_w${W}_l${L}_s${S}/log.txt
