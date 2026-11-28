#!/usr/bin/env bash
# Read-only: what the new machine offers for a Python 3.12 environment, and what the Mars environment is.
N="ssh -i $HOME/.ssh/mars_claude -o BatchMode=yes -o ConnectTimeout=10 narmety_vamshi@10.13.1.162"
echo "######## new machine"
$N 'echo "--- pythons"; ls /usr/bin/python3* 2>/dev/null | tr "\n" " "; echo; ls -d ~/miniconda3 ~/anaconda3 ~/.conda ~/.local/bin /opt/conda /opt/miniconda3 2>/dev/null; ls ~/.local/bin 2>/dev/null | head; echo "--- home (all)"; ls -a ~ | tr "\n" " "; echo; echo "--- internet"; curl -sI -m 8 https://pypi.org/simple/pip/ | head -1; curl -sI -m 8 https://github.com | head -1; echo "--- driver"; nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1; echo "--- limits"; ulimit -u; quota -s 2>/dev/null | tail -2; echo "--- egl"; ls /usr/lib/x86_64-linux-gnu/libEGL* 2>/dev/null | head -3; echo "--- tmux / rsync / git"; which tmux rsync git'
echo "######## Mars"
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh '~/venvs/dhav/bin/python --version; ~/venvs/dhav/bin/python -c "import torch, mujoco, sys; print(torch.__version__, torch.version.cuda, mujoco.__version__)"; ~/venvs/dhav/bin/pip freeze 2>/dev/null | wc -l; ~/venvs/dhav/bin/pip freeze 2>/dev/null | grep -i "mjlab\|mujoco\|warp\|torch\|rsl\|numpy\|^-e\| @ " | head -30; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; cd claude_stab; du -sh --exclude=logs --exclude=speed --exclude=ckpt . 2>/dev/null | tail -1; du -sh logs speed ckpt rith 2>/dev/null; ls'
