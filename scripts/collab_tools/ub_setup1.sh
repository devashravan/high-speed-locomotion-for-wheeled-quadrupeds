#!/usr/bin/env bash
# New machine step 1: create the work folder (only this folder is ever written), check pip / venv tooling.
cd "D:/inter iit/collab/tools"
ssh -i ~/.ssh/mars_claude -o BatchMode=yes narmety_vamshi@10.13.1.162 'mkdir -p ~/soumil_claude/claude_stab ~/soumil_claude/venvs ~/soumil_claude/.tmux ~/soumil_claude/bin && chmod 700 ~/soumil_claude && ls -ld ~/soumil_claude'
bash ub_cmd.sh 'echo HOME=$HOME; pwd; ls -a; python3 -m pip --version 2>&1 | head -1; python3 -c "import venv, ensurepip; print(\"venv ok\")" 2>&1 | tail -1; ls $XT_REAL_HOME/.conda 2>/dev/null | head -5; ls $XT_REAL_HOME/.conda/envs 2>/dev/null | head'
