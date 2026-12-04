#!/usr/bin/env bash
# Mars: which training events scale the leg motors' no-load speed (velocity_limit_motor), and the reset event list of
# the m30 run.
cd ~/claude_stab/m16p
echo "--- files writing velocity_limit_motor"
grep -rln "velocity_limit_motor" xterra_loco/mjlab --include=*.py | head
echo "--- reset events (m30.log)"
tr '\r' '\n' < m30.log | grep -a -A30 "Mode: 'reset'" | grep -a "|" | head -30
echo "--- startup / interval events"
tr '\r' '\n' < m30.log | grep -a -A14 "Mode: 'startup'\|Mode: 'interval'" | grep -a "|" | head -30
