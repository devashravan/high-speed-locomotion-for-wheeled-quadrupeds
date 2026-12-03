#!/usr/bin/env bash
# Training machine (3 Dec): objective 2 stage 8. m20 = copy stage from m18v @4724 with teacher = m18v + front-calf
# rate limit 0.6 rad per 20 ms step (smooth.py: alpha 1, r_fc 0.6, everything else off). Environment = m18v's recipe
# unchanged (slope column, pins, copy weights); only parent / anchor and teacher change.
set -e
R=~/claude_stab/m16p; PY=~/venvs/dhav/bin/python
cd $R
LOG=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m18v | tail -1)
mkdir -p checkpoints/m18v
cp $LOG/model_4724.pt checkpoints/m18v/model_4724.pt
cp $LOG/model_4724_jit.pt checkpoints/m18v/model_4724_jit.pt
$PY -W ignore ~/claude_stab/smooth_opt/smooth.py checkpoints/m18v/model_4724_jit.pt checkpoints/teachers/smoothc06_for_m20.pt 1 0.6 1000 1000 1000 1000 0
$PY -W ignore - <<'EOF'
import torch
b = torch.jit.load("checkpoints/m18v/model_4724_jit.pt"); t = torch.jit.load("checkpoints/teachers/smoothc06_for_m20.pt")
torch.manual_seed(0); h = 6; x = torch.randn(2000, 360)
with torch.no_grad():
    y, z = b(x), t(x)
last = x[:, 41 * h + 16 * (h - 1):41 * h + 16 * h]
other = [i for i in range(16) if i not in (2, 6)]
print("non-front-calf outputs identical:", torch.equal(y[:, other], z[:, other]))
print("front calf within last +- 2.4:", bool(((z[:, [2, 6]] - last[:, [2, 6]]).abs() <= 2.4 + 1e-5).all()))
print("front calf changed on", float((y[:, [2, 6]] != z[:, [2, 6]]).float().mean()), "of rows")
EOF
S=train/stages
sed -e 's#checkpoints/m17a/model_4415.pt#checkpoints/m18v/model_4724.pt#g' \
    -e 's#^STAGE_RUN_NAME="m18v"#STAGE_RUN_NAME="m20"#' -e 's#^export XT_D2_RUN="m18v"#export XT_D2_RUN="m20"#' \
    -e 's#teachers/slopeF25ys2_for_m18t.pt#teachers/smoothc06_for_m20.pt#' $S/m18v.env > $S/m20.env
echo '# m20 (3 Dec, objective 2 stage 8): from m18v @4724 (parent + anchor); teacher = m18v + front-calf target change <= 0.6 rad per step (SSD-chosen, calves only per the team lead); env = m18v recipe' >> $S/m20.env
diff $S/m18v.env $S/m20.env || true
df -Pm / | tail -1
