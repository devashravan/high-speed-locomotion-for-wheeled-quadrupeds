#!/usr/bin/env bash
# Read-only: Codex login state on this laptop + one-line probe on gpt-6.2-astra.
cd "D:/inter iit/collab"
C="C:/Users/acer/.claude/plugins/cache/openai-codex/codex/1.0.6/scripts/codex-companion.mjs"
node "$C" setup --json 2>/dev/null | head -30
codex login status 2>&1 | head -5
echo "--- probe"
echo "Reply with the single word OK." | node "$C" task --fresh --model gpt-6.2-astra --effort low 2>&1 | tail -3
