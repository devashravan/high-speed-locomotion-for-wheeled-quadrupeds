#!/usr/bin/env bash
# Laptop: package any m3x checkpoint into runs/<run>_<it>/ + zip (layout as runs/m35_6698).
# Usage: bash pack_any.sh <run name, e.g. m36a> <iteration> <teacher jit path for params/>
RUNN=$1; IT=$2; TJ=$3
cd "/d/inter iit/collab/obj5"
PYV="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
RUN=$(ssh -i "$K" $M "ls -d claude_stab/m16p/logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_$RUNN | tail -1")
D="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs/${RUNN}_$IT"
mkdir -p "$D/params"
scp -q -i "$K" $M:$RUN/model_$IT.pt $M:$RUN/model_${IT}_jit.pt "$D/"
scp -q -i "$K" $M:$RUN/params/agent.yaml $M:$RUN/params/env.yaml "$D/params/"
scp -q -i "$K" $M:$RUN/params/deploy.yaml "$D/params/deploy_written_by_training.yaml"
scp -q -i "$K" $M:claude_stab/m16p/train/stages/$RUNN.env "$D/params/"
cp pk/m26/deploy.yaml "$D/deploy.yaml"; cp pk/m26/deploy.yaml "$D/params/deploy.yaml"
cp m36_setup.sh patch_m28.py patch_m29.py patch_m30.py patch_m31.py patch_m32.py patch_m34.py patch_m35.py patch_m35b.py \
   patch_m36.py patch_m36b.py rbias.py x6qteach.py build_r_teachers.sh m36_gates.py ext_report.py "$D/params/"
cp "$TJ" "$D/params/teacher.pt"
for f in zero5_${RUNN}_$IT.json zero5_x_${RUNN}_$IT.json; do [ -f $f ] && cp $f "$D/params/"; done
[ -f ${RUNN}_rules$IT.txt ] && grep -v "^done " ${RUNN}_rules$IT.txt > "$D/params/motor_rules_$IT.txt"
md5sum "$D/model_${IT}_jit.pt" "$D/deploy.yaml"
cd "/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs" && "$PYV" -c "
import os, zipfile, hashlib
src = '${RUNN}_$IT'
with zipfile.ZipFile(src + '.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(src):
        z.write(root, root)
        for f in files:
            z.write(os.path.join(root, f), os.path.join(root, f))
z = zipfile.ZipFile(src + '.zip'); print(src + '.zip', os.path.getsize(src + '.zip'), 'bytes', z.testzip(), len(z.namelist()), 'files, jit md5', hashlib.md5(z.read(src + '/model_${IT}_jit.pt')).hexdigest())
"
