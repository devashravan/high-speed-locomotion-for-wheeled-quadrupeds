#!/usr/bin/env bash
# Mars side (29 Nov; the team lead: "i want everything pushed"): pack (1) the training code tree that produced e6 / p1 / p2
# (the patched xterra_loco package, text files only) and (2) the run folders of the lineage with every checkpoint
# still kept. Read-only on the tree; writes /tmp/claude_code.tgz and /tmp/claude_runs.tgz.
set -u
H=$HOME/claude_stab; cd $H
P=$(grep -l "arm21d2_env_cfg" $(find $H -maxdepth 8 -name phase4_arm21s_env_cfg.py -not -path "*/logs/*" 2>/dev/null) 2>/dev/null | head -1)
[ -n "$P" ] || { echo "patched task file not found"; exit 1; }
ROOT=${P%%/xterra_loco/*}
echo "code root: $ROOT"
( cd $ROOT && git rev-parse --short HEAD 2>/dev/null | sed 's/^/git head of the Mars tree: /'; git status --short 2>/dev/null | head -40 )
tar czf /tmp/claude_code.tgz -C $ROOT --exclude='__pycache__' --exclude='*.pyc' --exclude='*.STL' --exclude='*.stl' --exclude='*.obj' --exclude='*.dae' --exclude='*.png' --exclude='*.npz' --exclude='*.pt' xterra_loco
L=logs/him_rsl_rl/mjlab/dhav1w/highspeed
LIST=""
for tag in e6 p1 p2 p3 d2g d2f d2b; do
  for d in $(ls -d $L/*_$tag 2>/dev/null); do
    n=$(ls $d/model_*.pt 2>/dev/null | wc -l); mb=$(du -sm $d | cut -f1)
    echo "run $d: $n model files, $mb MB"
    if [ "$mb" -le 80 ]; then LIST="$LIST $d"; else
      K=$(ls $d/model_*.pt | grep -v _jit | sed 's/.*model_\([0-9]*\).pt/\1/' | sort -n | tail -1)
      for k in 1528 1399 1240 2000 $K; do for f in $d/model_$k.pt $d/model_${k}_jit.pt; do [ -f $f ] && LIST="$LIST $f"; done; done
      LIST="$LIST $d/params $(ls $d/events.out.tfevents.* 2>/dev/null | tr '\n' ' ')"
    fi
  done
done
tar czf /tmp/claude_runs.tgz $LIST
ls -la /tmp/claude_code.tgz /tmp/claude_runs.tgz | cut -c24-
tar tzf /tmp/claude_runs.tgz | grep -c "model_"
echo PACK_DONE
