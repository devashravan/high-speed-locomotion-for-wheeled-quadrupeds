#!/usr/bin/env bash
# Local (29 Nov): launch stage 3 run s3b on ub through Slurm (ONE job). Everything else is already on ub from
# ub_s3.sh; this copies the gated teacher package (Mars ckpt/pkg_ps_tq3, built here if missing) and the changed
# launch tools, then sbatch. Settings are in tools/slurm_payload.sh (lambda 1000, teacher tq3).  Log: tools/ub_s3b.txt
cd "D:/inter iit/collab/tools"
K="-i $HOME/.ssh/mars_claude -o BatchMode=yes"
UB=narmety_vamshi@10.13.1.162; UH=/home2/home/narmety_vamshi/soumil_claude
LOG=ub_s3b.txt; : > $LOG
TN=${XT_S3_TEACHER:-tc7}; SPEC=${XT_S3_SPEC:-kff=0,gate=5:6,wg=30:36,kfr=0.12,rt=0.01,rc=0.02,fc=-0.025}   # run s3d (payload default)
bash -n slurm_payload.sh && bash -n d5_go.sh || exit 1
# XT_S3_MODE=smoke: the job stops after the 13-update smoke run (flag file SMOKE_ONLY on ub); anything else = full run
FLAG='rm -f SMOKE_ONLY'; [ "${XT_S3_MODE:-go}" = smoke ] && FLAG='touch SMOKE_ONLY'
XT_HOST=mars bash mars_cmd.sh "cd claude_stab && { [ -f ckpt/pkg_ps_$TN/model_jit.pt ] || bash tools/mkt.sh $TN pkg_p2_2160_c70 '$SPEC' | tail -1; } && cat ckpt/pkg_ps_$TN/spec.txt && tar czf /tmp/claude_t.tgz ckpt/pkg_ps_$TN && du -k /tmp/claude_t.tgz" 2>&1 | tee -a $LOG
scp -q $K mars@10.61.0.192:/tmp/claude_t.tgz /tmp/claude_t.tgz || { echo "fetch from Mars failed"; exit 1; }
XT_HOST=mars bash mars_cmd.sh 'rm -f /tmp/claude_t.tgz'
scp -q $K /tmp/claude_t.tgz $UB:$UH/claude_stab/claude_t.tgz || { echo "copy to ub failed"; exit 1; }
python -c "compile(open('patch_objd2_alg.txt',encoding='utf-8').read(),'alg','exec'); print('alg block compiles')" || exit 1
scp -q $K d5_go.sh slurm_job.sbatch slurm_payload.sh patch_objd2.py patch_objd2_alg.txt $UB:$UH/claude_stab/tools/ || { echo "tool push to ub failed"; exit 1; }
bash ub_cmd.sh 'cd $HOME/claude_stab || exit 1; n=$(squeue -h -u $(id -un) | wc -l); if [ $n -gt 0 ]; then echo "this account already has a job - not submitting"; squeue -u $(id -un); exit 0; fi; tar xzf claude_t.tgz && rm -f claude_t.tgz; ls ckpt/pkg_ps_'$TN'/model_jit.pt || exit 1; '"$FLAG"'; ls SMOKE_ONLY 2>/dev/null; rm -f d2smoke.log; sbatch tools/slurm_job.sbatch; sleep 8; squeue -u $(id -un) -o "%.8i %.10j %.2t %.10M %.10l %b %R"' 2>&1 | tee -a $LOG
echo UB_S3B_END
