#!/usr/bin/env bash
# Local: READ-ONLY look at the stage 3 Slurm job on ub (queue, job output, smoke facts, training progress).
# -> tools/ub_s3_look.txt
cd "D:/inter iit/collab/tools"
R=${1:-s3a}
bash ub_cmd.sh 'cd $HOME/claude_stab; date -u +"%H:%M UTC"; squeue -u $(id -un) -h -o "%.8i %.2t %.10M"; O=$(ls -t slurm_*.out | head -1); echo "--- $O"; grep -av "already patched" $O | cut -c1-230 | tail -22; for f in d2smoke '$R'; do [ -f $f.log ] || continue; echo "--- $f.log"; grep -a "TrackBCPPO:\|Traceback\|Error\| exit [0-9]" $f.log | cut -c1-250 | tail -8; grep -a "Learning iteration" $f.log | tail -1; grep -a "d2_frac_pteach\|d2_frac_pband\|e_flat_frac\|d2_rmse_pteach_legs\|d2_rmse_pband_legs\|d2_rmse_sprint_legs\|d2_rmse_rest_legs\|Mean reward\|kl\b\|mean_kl\|d2_bc_rows" $f.log | tail -11 | cut -c1-110; done; ls logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_'$R'/ 2>/dev/null | tr "\n" " "' > ub_s3_look.txt 2>&1
cat ub_s3_look.txt
