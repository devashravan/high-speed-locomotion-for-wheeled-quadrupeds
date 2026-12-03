#!/usr/bin/env bash
# Codex planning round, gpt-6.2-sol high (team lead: "codex (sol at high effort)"), reads all of D:inter iit, writes in collab.
# give it all the access ... let him absolutely free"). gpt-6.2-astra, effort xhigh, working directory D:\inter iit so
# it can read every project folder; it writes its reply into collab\ (told: no git, no ssh, no source edits).
# Usage: codex_brawl.sh <round number> <brief file in collab> [fresh|resume]
N=${1:?round}; BRIEF=${2:?brief file}; MODE=${3:-fresh}
cd "D:/inter iit"
python collab/codex_usage.py 2>&1 | tail -2
FLAG="--fresh"; [ "$MODE" = resume ] && FLAG="--resume-last"
{ echo "Read D:\\inter iit\\collab\\$BRIEF and do exactly what it asks. Write D:\\inter iit\\collab\\${N}_codex_reply.md early in the turn and keep improving it; do not end the turn without that file."; echo; cat "collab/$BRIEF"; } > /tmp/claude_${N}_prompt.txt
node "C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs" task --write $FLAG \
  --model gpt-6.2-sol --effort high < /tmp/claude_${N}_prompt.txt > collab/${N}_codex_run.log 2>&1
echo "codex exit $?" >> collab/${N}_codex_run.log
tail -2 collab/${N}_codex_run.log | cut -c1-220
ls -la collab/${N}_codex_reply.md 2>&1 | cut -c1-120
python collab/codex_usage.py 2>&1 | tail -2
