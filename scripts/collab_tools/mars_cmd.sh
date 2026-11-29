#!/usr/bin/env bash
# Local helper: run the given argument string on the ACTIVE training machine (works around harness quoting).
# Since 27 Nov 2026 the active machine is the new shared server "ub" (the team lead: "run everything on that"), selected by
# the file ACTIVE_HOST next to this script; XT_HOST=mars forces Mars (old results / copying).
D="$(cd "$(dirname "$0")" && pwd)"
HOST=${XT_HOST:-$(cat "$D/ACTIVE_HOST" 2>/dev/null || echo mars)}
if [ "$HOST" = ub ]; then exec bash "$D/ub_cmd.sh" "$*"; fi
exec ssh -i ~/.ssh/mars_claude -o BatchMode=yes -o ServerAliveInterval=30 mars@10.61.0.192 "$*"
