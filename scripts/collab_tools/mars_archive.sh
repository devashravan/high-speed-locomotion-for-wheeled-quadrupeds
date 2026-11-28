#!/usr/bin/env bash
# Mars's disk is full (27 Nov). MOVE today's raw evaluator traces (timeseries.npz, substep.npz, per-run .log) of the
# finished Objective C analyses from ~/claude_stab/speed to the laptop archive, verify the archive, then remove ONLY
# those files on Mars. metrics.json, tables and everything else stay. Nothing outside ~/claude_stab is touched.
A="D:/inter iit/mars_archive/objc_27nov"; mkdir -p "$A"
df -h "D:/" | tail -1
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30"
M="ssh $K mars@10.61.0.192"
PAT='speed/cdiag_* speed/c1s_* speed/c1p_* speed/substep_* speed/corner_* speed/c2'
LIST='cd claude_stab && find '$PAT' -type f \( -name timeseries.npz -o -name substep.npz -o -name "*.log" \) 2>/dev/null'
N=$($M "$LIST | wc -l"); echo "files to move: $N"
$M "$LIST | tar cf - -T -" > "$A/objc_27nov_traces.tar" || { echo ARCHIVE_FAIL; exit 1; }
ls -la "$A/objc_27nov_traces.tar"
T=$(tar tf "$A/objc_27nov_traces.tar" | wc -l); echo "files in the archive: $T"
if [ "$N" -gt 0 ] && [ "$N" -eq "$T" ]; then
  $M "$LIST | xargs -r rm -f; df -h / | tail -1; cd claude_stab; ls speed/c1s_b1d_1076 | head -3; find speed/c1s_b1d_1076 -name metrics.json | wc -l"
  echo ARCHIVE_MOVED
else
  echo "ARCHIVE_MISMATCH: nothing removed on Mars"
fi
