#!/usr/bin/env bash
# Local: second prune of MY OWN leftovers on Mars before the heavy D screens (they write ~1 GB of traces):
# intermediate checkpoints of tonight's e2-e6 runs (screened ones and the last kept), wrapper test packages except the
# three referenced in the log, cached dash traces of labels other than the base. Prints free space before / after.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab/logs/him_rsl_rl/mjlab/dhav1w/highspeed; df -Pm / | awk "NR==2 {print \$4 \" MB free before\"}";
keep() { D=$(ls -d *_$1 2>/dev/null | tail -1); [ -n "$D" ] || return; shift; LAST=$(ls $D/model_*.pt | grep -v jit | sed "s/.*model_\([0-9]*\)\.pt/\1/" | sort -n | tail -1); for f in $D/model_*.pt; do n=$(echo $f | sed "s/.*model_\([0-9]*\).*/\1/"); k=0; for w in "$@" $LAST; do [ "$n" = "$w" ] && k=1; done; [ $k -eq 0 ] && rm -f $f; done; echo "$D: $(ls $D/model_*.pt | wc -l) files kept"; };
keep e2 1620 1660 1687; keep e3 1780 1846; keep e4 1750 1796; keep e5 1940 2015; keep e6 2000 2049;
cd $HOME/claude_stab/ckpt; for d in pkg_ws_* pkg_p2_* pkg_d18_* pkg_d19_*; do case $d in pkg_ws_f3c3r8c10|pkg_ws_a90f38|pkg_ws_a90f38rt6c8) ;; *) rm -rf $d ;; esac; done;
cd $HOME/claude_stab/speed; find d1 -name timeseries.npz ! -path "*d2g013509_1528*" -delete; rm -rf hs_measured/ws_* hs_measured/du_* hs_measured/e?_*; rm -f /tmp/claude_p0.tgz;
df -Pm / | awk "NR==2 {print \$4 \" MB free after\"}"'
