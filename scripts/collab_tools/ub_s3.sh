#!/usr/bin/env bash
# Local (29 Nov; the team lead: "check if the ub gpu is available, train on that"): move what stage 3 needs from Mars to
# the ub cluster (ub) and submit ONE Slurm job that runs tools/slurm_payload.sh (smoke, then run s3a).
#  1. Mars: build the teacher package tb4; tar the code tree, the p2 run folder (model_2160.pt + params), the teacher
#     and p2 packages.     2. laptop relay (the two machines do not talk to each other).
#  3. ub (only inside ~/soumil_claude/claude_stab): untar, push the patch / launch tools, sbatch.
# Nothing runs on ub outside the Slurm job except tar / cp / sbatch. Log: tools/ub_s3.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
UB=narmety_vamshi@10.13.1.162; UH=/home2/home/narmety_vamshi/soumil_claude
LOG=ub_s3.txt; : > $LOG
SPEC="kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025"
TOOLS="patch_objb1.py patch_objb1b.py patch_objb1c.py patch_objb3.py patch_objc1.py patch_objc2.py patch_objm1.py patch_objd1.py patch_objd2.py patch_objd2_alg.txt d5_go.sh b1_run.sh d5_series.py slurm_job.sbatch slurm_payload.sh"
for f in $TOOLS pwrap.py mars_mkt.sh; do [ -f "$f" ] || { echo "missing local tool $f" | tee -a $LOG; exit 1; }; done
python -m py_compile pwrap.py patch_objd2.py || exit 1
python -c "compile(open('patch_objd2_alg.txt',encoding='utf-8').read(),'alg','exec'); print('alg block compiles')" | tee -a $LOG
[ "${PIPESTATUS[0]}" = 0 ] || exit 1
bash -n slurm_payload.sh && bash -n d5_go.sh || exit 1
scp -q $K pwrap.py mars@10.61.0.192:claude_stab/tools/pwrap.py || exit 1
scp -q $K mars_mkt.sh mars@10.61.0.192:claude_stab/tools/mkt.sh || exit 1
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && df -Pm / | tail -1 | awk '{print \"mars free MB\", \$4}' && bash tools/mkt.sh tb4 pkg_p2_2160_c70 '$SPEC' | tail -1 && L=logs/him_rsl_rl/mjlab/dhav1w/highspeed && R=\$(ls -d \$L/*_p2 | tail -1) && tar czf /tmp/claude_ub.tgz --exclude='__pycache__' --exclude='*.pyc' --exclude='*.STL' --exclude='*.stl' --exclude='*.pt' --exclude='*.npz' xterra_loco scripts/mjlab && tar czf /tmp/claude_ub2.tgz \$R/model_2160.pt \$R/params ckpt/pkg_ps_tb4 ckpt/pkg_p2_2160_c70 && du -m /tmp/claude_ub.tgz /tmp/claude_ub2.tgz" 2>&1 | tee -a $LOG
grep -q "claude_ub2.tgz" $LOG || { echo "Mars step failed"; exit 1; }
SZ=$(grep "claude_ub.tgz" $LOG | awk '{print $1}' | head -1)
[ "${SZ:-999}" -lt 300 ] || { echo "code tar is $SZ MB - not relaying"; exit 1; }
scp -q $K mars@10.61.0.192:/tmp/claude_ub.tgz mars@10.61.0.192:/tmp/claude_ub2.tgz /tmp/ || { echo "fetch from Mars failed"; exit 1; }
XT_HOST=mars bash mars_cmd.sh 'rm -f /tmp/claude_ub.tgz /tmp/claude_ub2.tgz'
scp -q $K /tmp/claude_ub.tgz /tmp/claude_ub2.tgz $UB:$UH/claude_stab/ || { echo "copy to ub failed"; exit 1; }
scp -q $K $TOOLS $UB:$UH/claude_stab/tools/ || { echo "tool push to ub failed"; exit 1; }
bash ub_cmd.sh 'cd $HOME/claude_stab || exit 1; n=$(squeue -h -u $(id -un) | wc -l); if [ $n -gt 0 ]; then echo "this account already has a job - not submitting"; squeue -u $(id -un); exit 0; fi; ls $HOME/venvs/dhav/bin/python || exit 1; [ -d xterra_loco.pre_s3 ] || { cp -r xterra_loco xterra_loco.pre_s3; cp -r scripts/mjlab scripts_mjlab.pre_s3; }; tar xzf claude_ub.tgz && tar xzf claude_ub2.tgz && rm -f claude_ub.tgz claude_ub2.tgz; ls ckpt/pkg_ps_tb4/model_jit.pt logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_p2/model_2160.pt ckpt/pkg_a1e_919_c70/model_jit.pt logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1e/model_919.pt || exit 1; rm -f s3a.log d2smoke.log; sbatch tools/slurm_job.sbatch; sleep 8; squeue -u $(id -un) -o "%.8i %.10j %.2t %.10M %.10l %b %R"' 2>&1 | tee -a $LOG
echo UB_S3_END
