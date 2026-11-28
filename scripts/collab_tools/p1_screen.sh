#!/usr/bin/env bash
# Local (28 Nov): free Mars space from MY p1 leftovers (intermediate p1 checkpoints except 2080 / 2159, wrapper-search
# packages except the teachers em3w / em3 / g4), then screen p1 @2080 and @2159: 12-seed dashes at 0 / 30 ms, dash
# posture, limit shares.  -> tools/p1_screen.txt
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p1 | tail -1); for f in $R/model_*.pt; do case "$f" in *model_2080.pt|*model_2080_jit.pt|*model_2159.pt|*model_2159_jit.pt) ;; *) rm -f "$f" ;; esac; done; for d in ckpt/pkg_eg_* ckpt/pkg_ps_*; do case "$d" in *pkg_ps_em3w|*pkg_ps_em3|*pkg_ps_g4) ;; *) rm -rf "$d" ;; esac; done; rm -rf speed/d1/ps_* speed/hs_measured/ps_*; ls $R | tr "\n" " "; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"'
XT_JOBS=13 bash e_screen.sh p1 2080 2159 > /dev/null 2>&1
cat es_p1.txt es_p1_over95.txt > p1_screen_raw.txt 2>/dev/null
python ps_table.py p1_screen_raw.txt | tee p1_screen.txt
grep -a "disk low\|not exported\|Traceback" es_p1.txt | head -3
echo "P1_SCREEN_DONE"
