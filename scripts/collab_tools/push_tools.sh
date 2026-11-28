#!/usr/bin/env bash
# Copy the given collab/tools files to the ACTIVE training machine's claude_stab/tools/ (see mars_cmd.sh:
# ACTIVE_HOST file, XT_HOST=mars to force Mars). Usage: push_tools.sh <file> [...]
cd "D:/inter iit/collab/tools"
HOST=${XT_HOST:-$(cat ACTIVE_HOST 2>/dev/null || echo mars)}
if [ "$HOST" = ub ]; then exec bash ub_push.sh "$@"; fi
scp -i ~/.ssh/mars_claude -o BatchMode=yes "$@" mars@10.61.0.192:claude_stab/tools/ && echo "pushed: $*"
