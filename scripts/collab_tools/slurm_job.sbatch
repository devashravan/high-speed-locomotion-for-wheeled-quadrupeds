#!/bin/bash
#SBATCH -J soumil_c
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH -o /home2/home/narmety_vamshi/soumil_claude/claude_stab/slurm_%j.out
# the team lead's work on the shared cluster: everything stays under ~/soumil_claude (HOME is pointed there).
export XT_REAL_HOME=/home2/home/narmety_vamshi
export HOME=/home2/home/narmety_vamshi/soumil_claude
export TMUX_TMPDIR=$HOME/.tmux PATH=$HOME/bin:$PATH
cd $HOME/claude_stab || exit 9
echo "slurm job $SLURM_JOB_ID on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-none}, cpus ${SLURM_CPUS_PER_TASK:-?}, start $(date)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
bash tools/slurm_payload.sh
echo "slurm job end $(date)"
