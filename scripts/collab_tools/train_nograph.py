"""Run scripts/mjlab/train.py with Warp's CUDA mempool disabled, so mjlab skips CUDA-graph capture
(graph instantiation runs out of memory on this laptop). Usage: python train_nograph.py <train.py args>"""
import runpy
import sys
from pathlib import Path

import warp as wp

wp.init()
for d in wp.get_cuda_devices():
    wp.set_mempool_enabled(d, False)
sys.argv = ["scripts/mjlab/train.py", *sys.argv[1:]]
runpy.run_path(str(Path.cwd() / "scripts" / "mjlab" / "train.py"), run_name="__main__")
