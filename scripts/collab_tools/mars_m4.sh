#!/usr/bin/env bash
# Local (30 Nov): run a distillation (tools/slurm_payload.sh, the same payload the ub Slurm job runs) on MARS's GPU
# instead, in tmux claude_tr. The team lead: "Yes, train on Mars" (ub: all 6 GPUs taken, job 10559 queued for 2 days).
# Uses the RUN_ENV written by ub_m3.sh (run name, teacher, start checkpoint). Mars must have: the teacher package
# ckpt/pkg_ps_t<run>, the start checkpoint and p2 @2160 under logs/, the GPU free.
# Usage: mars_m4.sh [smoke]
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
M=mars@10.61.0.192
bash -n slurm_payload.sh && bash -n d5_go.sh || exit 1
python check_objd2.py || exit 1
cat RUN_ENV
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab; pgrep -u $(id -un) -f "train[.]py" > /dev/null && { echo "a training is already running on Mars"; exit 1; }; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; for f in d5_go.sh patch_objd2.py patch_objd2_alg.txt; do [ -f tools/$f.pre_m4 ] || cp tools/$f tools/$f.pre_m4; done; rm -f SMOKE_ONLY d2smoke.log' || exit 1
[ "${1:-go}" = smoke ] && XT_HOST=mars bash mars_cmd.sh 'touch claude_stab/SMOKE_ONLY'
scp -q $K d5_go.sh slurm_payload.sh patch_objd2.py patch_objd2_alg.txt $M:claude_stab/tools/ || { echo "tool push failed"; exit 1; }
scp -q $K RUN_ENV $M:claude_stab/RUN_ENV || { echo "RUN_ENV push failed"; exit 1; }
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab && tmux new-session -d -s claude_tr "bash tools/slurm_payload.sh > payload_mars.log 2>&1" && sleep 20 && tmux ls | grep claude_tr | cut -c1-40 && tail -4 payload_mars.log | cut -c1-200'
echo MARS_M4_STARTED
