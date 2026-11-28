#!/usr/bin/env bash
# Runs ON the new machine with HOME = the work folder (via ub_cmd.sh). Builds ~/venvs/dhav = Mars's environment:
# Python 3.12.7 + the pinned package list (req_mars.txt = Mars pip freeze without the editable project line).
# uv, its Python download and its cache all live under $HOME (the work folder).
set -u
cd $HOME
LOG=$HOME/env_build.log; : > $LOG
{
  echo "start $(date)"
  python3 -m pip install --user --quiet uv || { echo ENV_FAIL uv; exit 1; }
  UV=$HOME/.local/bin/uv; $UV --version
  $UV python install 3.12.7 || { echo ENV_FAIL python; exit 1; }
  [ -x $HOME/venvs/dhav/bin/python ] || $UV venv --python 3.12.7 $HOME/venvs/dhav || { echo ENV_FAIL venv; exit 1; }
  $UV pip install --python $HOME/venvs/dhav/bin/python -r $HOME/req_mars.txt || { echo ENV_FAIL install; exit 1; }
  $UV pip install --python $HOME/venvs/dhav/bin/python pip
  $HOME/venvs/dhav/bin/python --version
  CUDA_VISIBLE_DEVICES=${XT_GPU:-1} $HOME/venvs/dhav/bin/python -c "import torch, mujoco, mjlab, warp, rsl_rl; print('torch', torch.__version__, torch.version.cuda, 'cuda ok', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('mujoco', mujoco.__version__)"
  du -sh $HOME/venvs $HOME/.local $HOME/.cache 2>/dev/null
  echo "ENV_DONE $(date)"
} >> $LOG 2>&1
