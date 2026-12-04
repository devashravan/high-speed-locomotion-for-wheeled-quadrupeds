#!/usr/bin/env bash
# wait quietly for Codex round 259 to finish (max 60 min); print only every 4.5 min and at the end
L="/d/inter iit/collab/259_codex_run.log"
for i in $(seq 1 360); do
  if grep -q "codex exit" "$L" 2>/dev/null; then echo "CODEX259_DONE $(date +%H:%M)"; tail -3 "$L" | cut -c1-200; exit 0; fi
  if [ $((i % 27)) -eq 0 ]; then echo "wait $(date +%H:%M) reply $(wc -c < '/d/inter iit/collab/259_codex_reply.md') B"; fi
  sleep 10
done
echo CODEX259_TIMEOUT
