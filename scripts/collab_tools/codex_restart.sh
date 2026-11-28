#!/usr/bin/env bash
# Restart the companion's shared Codex runtime, then probe gpt-6.2-astra with a one-word task.
cd "D:/inter iit/collab"
node tools/codex_restart.mjs 2>&1 | tail -5
C="C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs"
echo "--- login"
codex login status 2>&1 | head -3
echo "--- probe"
echo "Reply with the single word OK." | node "$C" task --fresh --model gpt-6.2-astra --effort low 2>&1 | tail -4
echo "--- usage"
python codex_usage.py 2>&1 | tail -4
