#!/usr/bin/env bash
# Objective B1 (27 Nov, lead "Build the fine-tune"; design review 115 option A): PPO fine-tune of a1e_919 with a fixed
# whole-episode delay on all 16 actuator targets (0 / 10 / 20 / 30 ms at 20 / 20 / 30 / 30 % of the envs).
# Env = Arm21S1 settings of the Objective A runs (sprint cohort U(5.0, 7.2) on half the eligible flat envs, yaw lane on
# 40 % of flat tiles). Joint PPO, LR 1e-5 fixed, critic warm-up 10 updates, NO BC anchor (XT_Y_BC 0; the anchor file is
# loaded only for the drift read-outs). Usage: b1_run.sh <iterations> <num_envs> <run>
cd $HOME/train_root
IT=$1; NE=$2; RN=$3
# Shared machine (27 Nov): $HOME/GPU holds the index of an idle GPU chosen by tools/pick_gpu.sh; --device cuda:0 then
# means that GPU. No such file on the training machine (single GPU): unchanged there.
[ -f $HOME/GPU ] && export CUDA_VISIBLE_DEVICES=$(cat $HOME/GPU)
CK=$(ls -d $PWD/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_a1e | tail -1)/model_919.pt
[ -f $CK ] || { echo "missing $CK"; exit 1; }
# B1b: XT_B_INIT = start checkpoint (default a1e_919; the drift read-outs always compare against a1e_919),
#      XT_B_TASK = task suffix (ObjB1 default, ObjB1b = first leg-leg contact ends the episode)
INIT=${XT_B_INIT:-$CK}; TASK=${XT_B_TASK:-ObjB1}
[ -f $INIT ] || { echo "missing $INIT"; exit 1; }
export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
ANCH=${XT_B_ANCHOR:-$CK}                      # B1c: BC hold target (default a1e_919); XT_B_BCMASK=1 = low-delay envs only
[ -f $ANCH ] || { echo "missing $ANCH"; exit 1; }
export XT_Y_ANCHOR=$ANCH XT_Y_BC=${XT_Y_BC:-0} XT_B_LR=${XT_B_LR:-1e-5}
export XT_B_LAGS=${XT_B_LAGS:-0,2,4,6} XT_B_LAGP=${XT_B_LAGP:-0.2,0.2,0.3,0.3}
export XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=${XT_S_FRAC:-0.5} XT_S_VLO=${XT_S_VLO:-5.0} XT_S_VHI=${XT_S_VHI:-7.2}
export XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=45
# design review 116: force the configured LR after the resume restored Adam; no sprint-mask mode; std frozen as loaded
export XT_FORCE_LR_AFTER_LOAD=1 XT_S_MASK=0 XT_STD_KEEP=1
unset XT_STD
echo "start $RN task $TASK init $INIT anchor $ANCH bcmask ${XT_B_BCMASK:-0} lags $XT_B_LAGS p $XT_B_LAGP lr $XT_B_LR bc $XT_Y_BC $(date)" > $RN.log
~/venvs/dhav/bin/python -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-$TASK --device cuda:0 \
  --num_envs $NE --num_steps_per_env 48 --max_iterations $IT --seed 42 --resume_from $INIT --run_name $RN \
  --logger tensorboard --headless >> $RN.log 2>&1
RC=$?
echo "$RN exit $RC $(date)" >> $RN.log
exit $RC
