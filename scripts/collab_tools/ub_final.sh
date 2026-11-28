#!/usr/bin/env bash
# Check the host switch: the default now lands on the new machine inside the work folder; XT_HOST=mars still reaches Mars.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'echo "default -> $(hostname) HOME=$HOME"; ls claude_stab | tr "\n" " "; echo; du -sh $HOME; tmux ls 2>&1 | head -3; ls $XT_REAL_HOME | tr "\n" " "'
XT_HOST=mars bash mars_cmd.sh 'echo "XT_HOST=mars -> $(hostname) HOME=$HOME"'
bash push_tools.sh pick_gpu.sh
