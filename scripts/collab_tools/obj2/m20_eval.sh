#!/usr/bin/env bash
# Training machine (autopilot): evaluate m20 against m18v. (1) panel + blocks 10 cm + uneven 8 cm, seeds 3-14, for
# m18v, m20 @5033 and @4900; (2) team battery for m20 @5033 on noise seeds 0-2 (m18v's battery from the earlier
# qualification is reused: same script, seeds and settings).
set -u
H=$HOME/claude_stab; R=$H/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed
L=$(ls -d $R/*_m20 | tail -1)
for k in 5033 4900; do
  mkdir -p $H/ckpt/pkg_m20_$k; cp $L/model_${k}_jit.pt $H/ckpt/pkg_m20_$k/final.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_m20_$k/
done
mkdir -p $H/ckpt/pkg_q_m20; cp $L/model_5033_jit.pt $H/ckpt/pkg_q_m20/model_jit.pt; cp $H/ckpt/pkg_m18v_4724/deploy.yaml $H/ckpt/pkg_q_m20/
cd $H/smooth_opt
SP_PARENT=$H/ckpt/pkg_m18v_4724 SP_JOBS=16 bash run_sp.sh eval_ckpt.py run 3-14 pkg_m18v_4724=$H/ckpt/pkg_m18v_4724 m20_5033=$H/ckpt/pkg_m20_5033 m20_4900=$H/ckpt/pkg_m20_4900 > evalck_m20.log 2>&1
echo PANEL_DONE >> evalck_m20.log
bash qualify_ckpt.sh m20 m20=pkg_q_m20
for n in 0 1 2; do cp summary_qb_m18v_n$n.csv summary_qk_m20_m18v_n$n.csv; done
$HOME/venvs/dhav/bin/python qual_count.py . m20 m18v m20 >> qual_m20.txt
echo M20_EVAL_EXIT >> evalck_m20.log
