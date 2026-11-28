#!/usr/bin/env bash
# Local: read-only knee-stop analysis of saved runs on Mars (no new evaluator runs). Usage: d10_run.sh <label> [...]
cd "D:/inter iit/collab/tools"
scp -q -i ~/.ssh/mars_claude -o BatchMode=yes d10_knee.py mars@10.61.0.192:claude_stab/tools/ || exit 1
bash mars_cmd.sh "cd claude_stab; PYTHONPATH=\$PWD ~/venvs/dhav/bin/python -W ignore tools/d10_knee.py speed/d1 $*" > d10_knee.txt 2>&1
cat d10_knee.txt
