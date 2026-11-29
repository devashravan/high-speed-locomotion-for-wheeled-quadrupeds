#!/usr/bin/env bash
# What the Slurm job on ub runs (tools/slurm_job.sbatch calls this file).
# Payload 29 Nov: SPEED PLAN STAGE 3, run s3a (plans/speed_final_plan.md; the team lead: "yes train stage 3 ... train on
# [the ub GPU]"). Copy the rear-fold teacher b4 (p2 @2160 + kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025) into
# p2 @2160; teacher labels ONLY on straight, flat, unloaded rows commanded above 5 m/s (XT_D2_E_FLAT=1 + the stage 3
# lines in patch_objd2_alg.txt); every other row of the high band and everything else held to p2.
# Recipe otherwise = p1 / p2 / p3: LR 2e-5, 10 warm-up + 100 updates, ramp 30, checkpoint every 10.
# First a smoke run (13 updates, 256 envs); the real run starts only if the smoke exits 0 with no traceback.
set -u
cd $HOME/claude_stab
L=logs/him_rsl_rl/mjlab/dhav1w/highspeed
P2=$(ls $PWD/$L/*_p2/model_2160.pt 2>/dev/null | head -1)
# RUN s3b (29 Nov, the team lead: "even if there are some failures look to solve them, we need speed"): s3a copied only about
# half of the teacher (label error on the teacher rows flat at 0.053 action units from update 40; copy gradient 0.4-0.7
# of the PPO gradient, whose anti-tuck knee terms oppose the fold; rows outside the band drifted 0.024 from p2).
# ONE change in the training: the copy weight lambda 100 -> 1000 (XT_D2_LAM). Teacher = b4 with the shake gate L = 3
# (pkg_ps_tq3: 6.161 / 6.239, wheel distance 287.8 / 216.0, 1 of 12 block contacts).
# Teacher changed later on 29 Nov (the team lead: "fix the 2.5 degree nose up ... and then use that 6.17 teacher"):
# pkg_ps_tf6 = rear fold alone + rear knee 0.02 rad straighter + front shortening 0.0125 rad
# (kff=0,gate=5:6,wg=30:36,kfr=0.12,rc=0.02,fc=-0.0125: 6.194 / 6.187, pitch -1.9, distance 281.4 / 209.7).
# Teacher for run s3b (29 Nov morning, the team lead: "Yes, train rc2"): pkg_ps_trc2 = rear fold alone + rear knee 0.02 rad
# straighter, front legs untouched (kff=0,gate=5:6,wg=30:36,kfr=0.12,rc=0.02; 36 seeds: 6.183 / 6.200, pitch -2.0,
# wheel distance 273.8 / 187.0, obstacles 104 of 108). The student is gated on 36 seeds against p2's 283.2 / 197.5.
# RUN s3c (29 Nov afternoon, PREPARED, launch only on the team lead's go): the s3b recipe with ONE change, the teacher.
# pkg_ps_tb5 = rear fold 0.12 + front knee -0.025 + rear knee +0.01 (kff=0,gate=5:6,wg=30:36,kfr=0.12,fc=-0.025,rc=0.01;
# 36 seeds: 6.152 / 6.206, wheel distance 283.0 / 192.9, pitch -1.9, obstacles 51 of 54). s3b's students sat at
# pitch -2.2 and 277.9 mm; this teacher starts 0.1 deg lower in pitch and 9 mm wider than rc2.
# RUN s3d (29 Nov evening, PREPARED, launch only on the team lead's go; his words: "this phase has so many high speed
# checkpoints, instead of rejecting why dont we improve on them"). Two changes against s3c:
#  - the run STARTS from the fast checkpoint s3b @2260 (6.165 / 6.146); the hold target stays p2 @2160
#  - teacher pkg_ps_tc7 = p2 + rear fold 0.12 + rear thigh back 0.01 + rear knee +0.02 + front knee -0.025
#    (kff=0,gate=5:6,wg=30:36,kfr=0.12,rt=0.01,rc=0.02,fc=-0.025; 12 seeds 6.186 / 6.158, 288.2 / 213.3, pitch -2.0)
#  - and so the label ramp is 1 update instead of 30 (the start already has most of the teacher; a slow ramp would
#    first pull it back to p2)
# RUN m1 (29 Nov evening, PREPARED, launch only on the team lead's go): MERGE of the 26 Nov clone line into p2.
#  teacher pkg_ps_tmz1 = hand-over wrapper (tools/mixwrap.py): p2 @2160 below command 5 and on turning commands,
#    tqwa @750 with hips out 0.03 rad on straight commands above 6, linear in between. As a wrapper: 6.482 / 6.521,
#    wheels 37.0 rad/s, time at limit 4.9 / 30.9 / 32.0 %, dip 3.7, hips -2.2 / -0.5, tracks 370 / 389.
#  start and hold target p2 @2160; labels on EVERY row commanded above 5 (no flat-only mask; Codex 189), full labels
#  from the first actor update (ramp 1), lambda 1000, LR 2e-5, 10 warm-up + 300 updates, checkpoints every 10.
R=${XT_S3_RUN:-m1}
T=$PWD/ckpt/pkg_ps_${XT_S3_TEACHER:-tmz1}/model_jit.pt
I0=$(ls $PWD/$L/*_${XT_S3_INIT_RUN:-p2}/model_${XT_S3_INIT_CK:-2160}.pt 2>/dev/null | head -1)
export XT_D2_LAM=${XT_S3_LAM:-1000}
[ -f "$P2" ] && [ -f "$T" ] && [ -f "$I0" ] || { echo "PAYLOAD_FAIL missing p2 checkpoint, start checkpoint or teacher: [$P2] [$I0] [$T]"; exit 1; }
echo "start $I0 | hold target $P2 | teacher $T"
export XT_D2_INIT=$I0 XT_D2_ANCHOR=$P2
export XT_D2_ITERS=${XT_S3_ITERS:-310} XT_D2_LR=2e-5 XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5 XT_D2_WTURN=0.2 XT_D2_TURN_PARENT=1 XT_D2_WFREE=0.2
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0
export XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_P_JIT=$T XT_D2_P_RAMP=${XT_S3_RAMP:-1} XT_D2_P_W=1.0 XT_D2_P_CX=5 XT_D2_P_CXMAX=1e9
export XT_D2_E_FLAT=${XT_S3_FLAT:-0} XT_D2_NOWATCH=1
unset XT_D2_E_ROFF XT_D2_NOANCHOR1
export XT_FG=1                       # no tmux: the training stays inside this Slurm job
rm -rf $L/*_d2smoke; rm -f d2smoke.log
bash tools/d5_go.sh smoke 2>&1 | grep -v "already patched" | tail -4
grep -a "d2smoke exit\|TrackBCPPO:\|Traceback\|AssertionError\|Error" d2smoke.log | cut -c1-260 | tail -12
grep -a "d2_frac_pteach\|d2_frac_pband\|e_flat_frac\|d2_rmse_pteach_legs\|d2_rmse_pband_legs\|kl_ppo\|jbc_grad_ratio\|jbc_lambda\|s3_copy\|s3_rk" d2smoke.log | tail -16 | cut -c1-120
if grep -qa "d2smoke exit 0" d2smoke.log && ! grep -qa "Traceback" d2smoke.log; then
  rm -rf $L/*_d2smoke
  echo "SMOKE_OK $(date)"
  XT_D2_RUN=$R bash tools/d5_go.sh 2>&1 | grep -v "already patched" | tail -3
  grep -a "$R exit\|Traceback" $R.log | tail -3
  ls $L/*_$R/ 2>/dev/null | tr '\n' ' '
else
  echo "SMOKE_FAILED - the real run was NOT started"; tail -25 d2smoke.log | cut -c1-220
fi
echo "PAYLOAD_DONE $(date)"
