#!/usr/bin/env bash
# Copy the given collab/tools files to the NEW machine's work folder (~/soumil_claude/claude_stab/tools/).
cd "D:/inter iit/collab/tools"
scp -i ~/.ssh/mars_claude -o BatchMode=yes "$@" narmety_vamshi@10.13.1.162:soumil_claude/claude_stab/tools/ && echo "pushed to ub: $*"
