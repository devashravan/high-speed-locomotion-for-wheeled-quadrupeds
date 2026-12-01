#!/usr/bin/env bash
# Mars (1 Dec): launch run L1 (collab/PLAN_M15_LAUNCH.md; the team lead "Go, dip mean <= 4"). Task ObjL1 =
# m14's ObjD2 environment exactly (the exports below repeat tools/slurm_payload.sh with m14's RUN_ENV) plus the L
# cohort / release window / launch rewards / trunk-contact termination of tools/patch_objl1.py.
# Start AND hold target = m14 @3289; the hold target is m14 on every row (weights 1, parent turn target, no teacher jit)
# except the release rows (weight 0). lambda 1000, LR 1e-5, 10 critic-only + XT_L1_ITERS-10 actor updates, saves every 10.
# First a smoke (13 updates, 256 envs = 10 frozen-actor updates + 3); the run starts only if the smoke is clean and
# SMOKE_ONLY is absent. Usage (tmux claude_tr): bash tools/payload_l1.sh > payload_l1.log 2>&1
set -u
cd $HOME/claude_stab
if [ -f L1_ENV ]; then echo "--- L1_ENV:"; cat L1_ENV; . ./L1_ENV; echo "---"; fi
L=logs/him_rsl_rl/mjlab/dhav1w/highspeed
R=${XT_L1_RUN:-m15l}
I0=$(ls $PWD/$L/*_m14/model_3289.pt 2>/dev/null | head -1)
[ -f "$I0" ] || { echo "PAYLOAD_FAIL missing m14 @3289"; exit 1; }
echo "start + hold target $I0"
export XT_D2_INIT=$I0 XT_D2_ANCHOR=$I0
# ---- m14's environment (tools/slurm_payload.sh + RUN_ENV of run m14) ----
export XT_B_TERM_ALL=1 XT_D2_LAM=${XT_L1_LAM:-1000} XT_M2_SHAKE_L=0
export XT_M2_MIRROR=0.75 XT_M2_LINE=0.5 XT_M2_PUSH=0.3
export XT_M2_W_GAP=2.0 XT_M2_W_KNEE=0.25 XT_M2_W_REC=1.0 XT_M2_REC_S=4.0
export XT_D2_P_CW=0.3 XT_D2_LAUNCH_W=-1 XT_D2_LAUNCH_WS=10 XT_D2_HARD_WZ=0.2,1.0
export XT_D2_SFRAC=0.4 XT_D2_FRAC=1.0 XT_D2_FRAC_ROUGH=0.25
export XT_D2_MIX=0.15,0.10,0.20,0.25,0.20,0.10 XT_D2_TURN_VX=2.0,5.5
export XT_D2_W_LIN=1.0 XT_D2_W_CALF=4.0 XT_D2_CALF_M=0.15 XT_D2_CALF_ALL=1 XT_D2_CALF_PRED=0.02
export XT_D2_W_TUCKX=3.0 XT_D2_X_BACK=0.06 XT_D2_BAND=2.0,5.2 XT_D2_BAND_TURNS=1 XT_D2_OVER_WIDE=0
export XT_D2_RAMP_DEC=3.5 XT_D2_W_BRAKE=2.0 XT_D2_W_PITCH=2.0 XT_D2_STOP_FRAC=0.5 XT_D2_SPRINT_SHORT=0.4
export XT_D2_E_ON=1 XT_D2_E_WPROJ=0 XT_D2_E_WFADE=0
export XT_D2_E_ETA95=0 XT_D2_E_ETA985=0 XT_D2_E_WHEEL0=0 XT_D2_E_LEG0=0 XT_D2_E_L985=0 XT_D2_E_W_OVER=0
export XT_D2_E_W_SPEED=0 XT_D2_E_W_FA=0 XT_D2_E_W_TRK=0
export XT_D2_E_FLAT=0 XT_D2_NOWATCH=1 XT_D2_LAT=0.15 XT_D2_LAT_V=0.15,1.0
export XT_D2_VEC=0.30 XT_D2_VEC_VX=0.5,6.5 XT_D2_TOP=0.2 XT_D2_TOP_VX=5.6,7.0
# ---- L1: hold = m14 everywhere (weights 1, parent as turn target, no teacher jit), release rows free ----
export XT_D2_WSTAND=1.0 XT_D2_WSPRINT=1.0 XT_D2_WSPRINT_HIP=1.0 XT_D2_WTURN=1.0 XT_D2_TURN_PARENT=1
export XT_D2_WREST=1.0 XT_D2_WFREE=1.0 XT_D2_BAND_W=-1
unset XT_D2_P_JIT XT_D2_E_ROFF XT_D2_NOANCHOR1
export XT_D2_ITERS=${XT_L1_ITERS:-130} XT_D2_LR=${XT_L1_LR:-1e-5}
export XT_L1_FRAC=${XT_L1_FRAC:-0.20} XT_L1_MIX=${XT_L1_MIX:-0.40,0.35,0.25} XT_L1_CMD=${XT_L1_CMD:-7.0}
export XT_L1_WIN=${XT_L1_WIN:-3.0} XT_L1_LOAD=${XT_L1_LOAD:-0.30} XT_L1_LAGS=${XT_L1_LAGS:-0,2,4}
export XT_L1_LAGP=${XT_L1_LAGP:-0.30,0.35,0.35} XT_L1_SELF=${XT_L1_SELF:-1}
export XT_L1_PPO_MASK=${XT_L1_PPO_MASK:-0} XT_L1_FRESH_ADAM=${XT_L1_FRESH_ADAM:-0}
export XT_FG=1
rm -rf $L/*_l1smoke; rm -f l1smoke.log
bash tools/d5_go_l1.sh smoke 2>&1 | grep -v "already patched" | tail -4
grep -a "l1smoke exit\|LaunchBCPPO\|TrackBCPPO:\|Traceback\|AssertionError\|Error" l1smoke.log | cut -c1-260 | tail -14
echo "--- smoke stats (last values):"
grep -a "l1_ppo_frac\|l1_adv_off_absmax\|Adam moments\|l1_stats\|l1_release_frac\|Episode_Reward/l1_\|b1b_contact_terms\|jbc_grad_ratio\|kl_ppo\|d2_rmse_l1\|d2_frac_l1\|b1_lag[0-9]*_frac\|Episode_Termination" l1smoke.log | tail -60 | cut -c1-130
if [ -f $HOME/claude_stab/SMOKE_ONLY ]; then echo "SMOKE_ONLY: stopping after the smoke run ($(grep -a 'l1smoke exit' l1smoke.log | tail -1))"; echo "PAYLOAD_DONE $(date)"; exit 0; fi
if grep -qa "l1smoke exit 0" l1smoke.log && ! grep -qa "Traceback" l1smoke.log; then
  rm -rf $L/*_l1smoke
  echo "SMOKE_OK $(date)"
  XT_D2_RUN=$R bash tools/d5_go_l1.sh 2>&1 | grep -v "already patched" | tail -3
  grep -a "$R exit\|Traceback" $R.log | tail -3
  ls $L/*_$R/ 2>/dev/null | tr '\n' ' '
else
  echo "SMOKE_FAILED - the real run was NOT started"; tail -25 l1smoke.log | cut -c1-220
fi
echo "PAYLOAD_DONE $(date)"
