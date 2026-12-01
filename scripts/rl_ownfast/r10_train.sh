#!/usr/bin/env bash
# rl_ownfast stage r10 (1 Dec 2026; plans 31 / 33): r9t's launcher (r7t2's: mid-speed teacher r6a2 @70 + table
# cal_r6a2_70.json, lateral teacher, hip hold off) with the r4 sprint teacher replaced by the r10 turf teacher
# (XT_R10_JIT on turf-cohort rows commanded >= 6.5, weight XT_R10_W); task Phase4-R10 (25 % field cohort, XT_R10_SHARE).
# The BC anchor is the base unless XT_R9_ANCHOR is set (agreed: base = anchor = r9tb @89).
# Formerly: rl_ownfast stage r7t (1 Dec 2026): r6a2 settings + the per-delay mid-speed teacher recalibrated on the base (r6a2 @70).
# Plan: plans/rl_ownfast/22_brief_r7t.md. Task: xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R7t; trainer rl/r7_bc.py
# (phase4_r1_env_cfg.py + rl/r1_bc.py, built on ObjD2). Logs: logs/him_rsl_rl/mjlab/dhav1w/phase4-r1/<TS>_<run>/.
#
# Every setting of the p2 stage (scripts/mars_lineage/d5_run_p2.sh through d5_go.sh / b1_run.sh) is reproduced below,
# except: no posture teacher (the anchor IS p2), --warm_start instead of --resume_from (fresh optimizer and update
# counter, as agreed), and the r1 settings (XT_R1_*). Runs from the repo root.
#
#   scripts/rl_ownfast/r7t_train.sh <base.pt> <run_name> [num_envs] [iterations] [device] [-- extra train.py args]
#   e.g. scripts/rl_ownfast/r7t_train.sh runs/rl_ownfast_r6a2_70/model_70.pt r7t 4096 90 cuda:0  (XT_R2_TEACHER_JIT = r1b @89 jit, XT_R6_LAT_JIT = r6a2's lateral teacher jit, XT_R5_MID_JIT = the base jit)
set -euo pipefail
BASE=$(realpath "$1"); RN=$2; NE=${3:-4096}; IT=${4:-90}; DEV=${5:-cuda:0}
shift $(( $# < 5 ? $# : 5 )); [ "${1:-}" = "--" ] && shift
[ -f "$BASE" ] || { echo "missing $BASE" >&2; exit 1; }
PY=${PY:-python}

export PYTHONPATH=$PWD XT_STAGE=5 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ---- trainer (b1_run.sh / d5_go.sh): BC anchor = the base, lambda 100, lr 2e-5 fixed, std frozen as loaded ----
# r9t: the BC anchor may differ from the start weights (arm r9tb starts from r9sb @89, anchor r7t2 @70)
export XT_Y_ANCHOR=$(realpath ${XT_R9_ANCHOR:-$BASE}) XT_Y_BC=100 XT_B_LR=2e-5 XT_B_FAIL=100 XT_B_BCMASK=0 XT_B_TERM_ALL=1
# Delay per episode in physics steps (5 ms): 0 / 10 / 15 / 20 / 30 ms. r1b (29 Nov, owner): weight on 15-20 ms, the delay
# expected on the hardware; 30 ms kept for margin. p2 and r1 used 0,2,4,6 at 0.2,0.2,0.3,0.3.
export XT_B_LAGS=${XT_B_LAGS:-0,2,3,4,6} XT_B_LAGP=${XT_B_LAGP:-0.25,0.15,0.2,0.25,0.15}
export XT_Y_FLAT=0.4 XT_Y_ROUGH=0.0 XT_S_FRAC=0.4 XT_S_VLO=5.0 XT_S_VHI=7.2 XT_S_CLIP=0 XT_S_WREQ=0 XT_S_WTH=40
export XT_FORCE_LR_AFTER_LOAD=1 XT_S_MASK=0 XT_STD_KEEP=1
unset XT_STD XT_D2_E_ROFF XT_D2_E_FLAT XT_D2_NOANCHOR1 XT_D2_P_JIT
# ---- D cohort, rewards and holds exactly as the p2 stage (d5_run_p2.sh + d5_go.sh defaults) ----
export XT_D2_TURN_JIT=unused XT_D2_TURN_PARENT=1 XT_D2_WSTAND=1.0 XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0
export XT_D2_WTURN=0.2 XT_D2_WREST=0.01 XT_D2_WFREE=0.2
export XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25 XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5
# r2a: more reverse / creep commands on clean flat rows (reverse, creep, forward, mid, turn, hard turn)
export XT_D2_MIX_FLAT=0.20,0.25,0.15,0.15,0.15,0.10
export XT_D2_W_TRACK=1.0 XT_D2_W_OVER=2.0 XT_D2_W_YAW=1.0 XT_D2_W_TRACKW=0.35
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
# ---- r1 (agreed plan): values are the phase4_r1_env_cfg.py / r1_bc.py defaults, written out for the record ----
export XT_R1_FLIP=${XT_R1_FLIP:-1} XT_R1_KP_LO=0.85 XT_R1_KP_HI=1.15 XT_R1_KP_NOMINAL_FRAC=0.5 XT_R1_PAIR_P=1.0
export XT_R1_W_BAND=1.0 XT_R1_RELAX=0.35 XT_R1_RELAX_MAN=0.2 XT_R1_RAMP=30 XT_R1_STAND_ZERO=${XT_R1_STAND_ZERO:-wheels}
export XT_R1_UPDATES=$IT XT_R1_SAVE=10 XT_R1_PAIR_TURN_FRAC=1.0   # r2a: no paired corner stops (owner)
# ---- r2a (agreed plan 08): values are the phase4_r2_env_cfg.py / r2_bc.py defaults, written out for the record ----
export XT_R2_GATE_T=0.25 XT_R2_GATE_BLEND=0.5 XT_R2_POSE_SCALE=0.10 XT_R2_W_POSE=0.5 XT_R2_W_MOTION=0.5 XT_R2_W_WHEEL=0.1
export XT_R2_W_TRACK_LOW=1.0 XT_R2_LOW_LO=0.20 XT_R2_LOW_HI=2.0 XT_R2_SETTLE_S=1.0 XT_R2_STANCE_LEG_W=0.1 XT_R2_LOW_WHEEL_W=0.1
# ---- r2a2 (agreed plan 10) ----
: "${XT_R2_TEACHER_JIT:?set XT_R2_TEACHER_JIT to the r1b @89 jit (the low-speed map is calibrated on r1b)}"
export XT_R2_TEACHER_JIT XT_R2A2_QUOTA=0.2 XT_R2A2_LOW_OTHER_WHEEL_W=0.0 XT_R2A2_STANCE_CAP=0.15
# ---- r3 (plan 11, Codex review): sprint thigh / knee release per arm (A 0.35, B 0.1), wheel cap 40 above ----
export XT_R3_STAND_SHARE=0.25 XT_R3_SEQ_P=0.10 XT_R3_SPRINT_RELAX=${XT_R3_SPRINT_RELAX:-0.35} XT_R3_STANCE_GAIN=0.5 XT_R3_STANCE_CAP=0.05
# ---- r6a: hip hold (k, dead band rad, cap rad) and lateral teacher = the base at the calibrated lateral command ----
: "${XT_R6_LAT_JIT:?set XT_R6_LAT_JIT to the jit of the base policy}"
export XT_R6_LAT_JIT XT_R6_LAT_CAL=${XT_R6_LAT_CAL:-$PWD/scripts/rl_ownfast/latcal_r5t70.json}
# r7t2: run with XT_R6_HIP_K=0 on any base from r6a2 on (it already holds; see rl/r6_bc.py)
export XT_R6_HIP_K=${XT_R6_HIP_K:-0} XT_R6_HIP_BAND=${XT_R6_HIP_BAND:-0.10} XT_R6_HIP_CAP=${XT_R6_HIP_CAP:-0.15}
# r6a: share 0.5 of the free flat rows, weight 1. r6a2 (more lateral, owner 30 Nov): share 0.8, weight 3.
export XT_R6_LAT_P=${XT_R6_LAT_P:-0.8} XT_R6_LAT_W=${XT_R6_LAT_W:-3.0} XT_R6_LAT_VY=0.1,0.5 XT_R6_LAT_LO=0.05 XT_R6_LAT_HI=0.55 XT_R6_LAT_VX=2.2

# r6a3 (reverse, owner 30 Nov): set XT_R6_REV_JIT (+ XT_R6_REV_CAL, XT_R6_REV_FRAC, XT_R6_REV_W) to add the reverse teacher
export XT_R6_REV_JIT=${XT_R6_REV_JIT:-} XT_R6_REV_CAL=${XT_R6_REV_CAL:-$PWD/scripts/rl_ownfast/revcal_r6a70.json}
export XT_R6_REV_FRAC=${XT_R6_REV_FRAC:-0.0} XT_R6_REV_W=${XT_R6_REV_W:-1.0} XT_R6_REV_LO=-1.05 XT_R6_REV_HI=-0.3

# ---- r7t: mid-speed teacher = the base (r6a2 @70) at the per-delay calibrated command, band 2.75 - 6.5 with a 0.25
# taper (full correction 3.0 - 6.25, none at the 7 dash command), sprint-set rows included, row weight 3 (Codex review);
# 0 ms episodes 0.10 -> 0.25 (XT_B_LAGP above) so the student has to tell the delay ----
: "${XT_R5_MID_JIT:?set XT_R5_MID_JIT to the jit of the base policy}"
export XT_R5_MID_JIT XT_R5_CAL=${XT_R5_CAL:-$PWD/scripts/rl_ownfast/cal_r6a2_70.json}
export XT_R5_LO=${XT_R5_LO:-2.75} XT_R5_HI=${XT_R5_HI:-6.5} XT_R5_TAPER=0.25 XT_R5_W=${XT_R5_W:-3.0} XT_R5_SPRINT=${XT_R5_SPRINT:-1}

# ---- r10: turf teacher on the field cohort ----
# XT_R10_JIT empty = no teacher; XT_R10_W_KNEE > 0 = front-knee overspeed penalty (round 2 of plan 33)
export XT_R10_JIT=${XT_R10_JIT:-} XT_R10_CX=${XT_R10_CX:-6.49} XT_R10_W=${XT_R10_W:-1.0} XT_R10_SHARE=${XT_R10_SHARE:-0.25}
export XT_R10_W_KNEE=${XT_R10_W_KNEE:-0} XT_R10_KNEE_V0=${XT_R10_KNEE_V0:-12.0}
# round 3: anchor sprint hold on non-turf sprint rows (weight; 0 = off), leg BC scale on turf sprint rows (1 = none)
export XT_R10_HOLD_W=${XT_R10_HOLD_W:-0} XT_R10_TURF_LEGS=${XT_R10_TURF_LEGS:-1} XT_R10_TURF_COLS=${XT_R10_TURF_COLS:-}
# r11 (plan 34): teacher on all sprint rows (1 = on), leg BC scale on the teacher rows after the blend (speed arm)
export XT_R10_TEACH_ALL=${XT_R10_TEACH_ALL:-0} XT_R10_SPRINT_LEGS=${XT_R10_SPRINT_LEGS:-1}

mkdir -p logs
{ echo "start $RN base $BASE envs $NE iterations $IT device $DEV $(date) commit $(git rev-parse --short HEAD 2>/dev/null)";
  env | grep -E "^XT_" | sort; } > "logs/$RN.settings"
exec "$PY" -u scripts/mjlab/train.py --task xTerra-Mjlab-Velocity-HighSpeed-Dhav1w-Phase4-R10 --device "$DEV" \
  --num_envs "$NE" --num_steps_per_env 48 --max_iterations "$IT" --seed ${XT_SEED:-42} --warm_start "$BASE" --run_name "$RN" \
  --logger tensorboard --headless "$@"
