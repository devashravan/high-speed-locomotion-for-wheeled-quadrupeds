#!/usr/bin/env bash
# Local, read-only: package versions of the training environment on ub and of the evaluation environment on Mars
# (package metadata only, nothing is imported or run on a GPU).
cd "D:/inter iit/collab/tools"
Q='import importlib.metadata as m, sys
for p in ("mjlab", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib", "torch", "numpy"):
    try:
        print(p, m.version(p))
    except Exception as e:
        print(p, "?", type(e).__name__)
print("python", sys.version.split()[0])'
echo "== ub (training)"; bash ub_cmd.sh "\$HOME/venvs/dhav/bin/python -c '$Q'; nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1"
echo "== mars (evaluation, earlier stages)"; XT_HOST=mars bash mars_cmd.sh "~/venvs/dhav/bin/python -c '$Q'; nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1"
