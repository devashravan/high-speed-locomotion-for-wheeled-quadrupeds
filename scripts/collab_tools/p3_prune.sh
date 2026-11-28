#!/usr/bin/env bash
# Local: free disk on Mars before the tracking run p3 (664 MB free, limit 600). Only inside ~/claude_stab, only run
# directories of mine that are dead ends: CleanScratch pilots (abandoned 25 Nov) and e9 / e10 (rejected 28 Nov).
# In each, the highest-numbered checkpoint (+ its jit), params and event files are KEPT; other model_*.pt are removed.
# The listing before deletion is saved.  -> tools/p3_prune.txt
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed || exit 1
for d in *_cs1_pilot *_cs1_pilot3c *_cs1_pilot3d *_e9 *_e10; do
  [ -d "$d" ] || { echo "MISSING $d"; continue; }
  K=$(ls $d/model_*.pt 2>/dev/null | grep -v _jit | sed "s/.*model_\([0-9]*\).pt/\1/" | sort -n | tail -1)
  echo "== $d: $(ls $d/model_*.pt 2>/dev/null | wc -l) model files, $(du -sm $d | cut -f1) MB, keeping $K"
  [ -n "$K" ] || continue
  for f in $d/model_*.pt; do case "$f" in */model_$K.pt|*/model_${K}_jit.pt) ;; *) rm -f "$f" ;; esac; done
  echo "   now: $(ls $d | tr "\n" " ") = $(du -sm $d | cut -f1) MB"
done
df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"' > p3_prune.txt 2>&1
cat p3_prune.txt
