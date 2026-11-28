#!/usr/bin/env bash
# Verify the laptop archive made by mars_archive.sh (file count = Mars's list), then remove ONLY those files on Mars.
cd "D:/inter iit/mars_archive/objc_27nov" || exit 1
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30"
M="ssh $K mars@10.61.0.192"
PAT='speed/cdiag_* speed/c1s_* speed/c1p_* speed/substep_* speed/corner_* speed/c2'
LIST='cd claude_stab && find '$PAT' -type f \( -name timeseries.npz -o -name substep.npz -o -name "*.log" \) 2>/dev/null'
tar tf objc_27nov_traces.tar | LC_ALL=C sort > archive_list.txt
$M "$LIST" | LC_ALL=C sort > mars_list.txt
T=$(wc -l < archive_list.txt); N=$(wc -l < mars_list.txt); echo "archive $T files, Mars $N files"
if [ "$N" -gt 0 ] && diff -q archive_list.txt mars_list.txt > /dev/null; then
  $M "$LIST | xargs -r rm -f; df -h / | tail -1; cd claude_stab; find speed/c1s_b1d_1076 -name metrics.json | wc -l; du -sh speed"
  echo ARCHIVE_MOVED
else
  echo "ARCHIVE_MISMATCH: nothing removed on Mars"; diff archive_list.txt mars_list.txt | head -5
fi
