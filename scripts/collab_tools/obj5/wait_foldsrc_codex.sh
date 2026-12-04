#!/usr/bin/env bash
# Laptop: wait until the Mars fold-source screen ends AND Codex 247 has exited (checks every 30 s).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
a=0; b=0
while [ $a = 0 ] || [ $b = 0 ]; do
  if [ $a = 0 ] && ssh -i "$K" $M "grep -q FOLDSRC_EXIT claude_stab/obj5/foldsrc.log" 2>/dev/null; then a=1; echo "FOLDSRC done"; fi
  if [ $b = 0 ] && grep -q "codex exit" "/d/inter iit/collab/247_codex_run.log" 2>/dev/null; then b=1; echo "CODEX done"; fi
  sleep 30
done
echo BOTH_DONE
