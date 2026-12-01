#!/usr/bin/env bash
# Local chain (30 Nov, NO training): posture, sprint turn, turning at 1 / 2 / 4 and braking of the PICK m3 @2380 under
# the FLIPPED braking law (the gate tools do not pass XT_LEG_BRAKE, so my evaluator copy ~/claude_stab/rith gets the
# same file default as evalhs: ~/claude_stab/LEG_BRAKE_DEFAULT, env still wins; the file is removed at the end).
# Fresh label m3f_2380 (package copy) so nothing is served from the plateau cache.
#   -> p1_m3f_2380.txt, ey_m3f_2380.txt, s3g_ym_m3f.txt, s3g_brake_m3f.txt
cd "D:/inter iit/collab/tools"
mc() { for k in 1 2 3 4 5 6; do XT_HOST=mars bash mars_cmd.sh "$1" && return 0; rc=$?; [ $rc -ne 255 ] && return $rc; sleep 15; done; return 255; }
BUSY='tmux ls 2>/dev/null | grep -Eq "^claude_(ps|d12|eg|bk|p1|cp|s3|s4|s5|d5|ey|ym|ln)" || pgrep -f "eval_(scenario|policy)_dhav1w" > /dev/null'
waitfree() { for i in $(seq 1 480); do mc "$BUSY"; rc=$?; [ $rc -eq 1 ] && break; sleep 20; done; }
waitfree
mc "cd claude_stab && python3 - <<'PYEOF'
import os, io
p = os.path.expanduser('~/claude_stab/rith/scripts/_actuator.py')
s = io.open(p, encoding='utf-8').read()
old = '_XT_BRAKE_MIRROR = _os.environ.get(\"XT_LEG_BRAKE\", \"\") == \"mirror\"'
if 'LEG_BRAKE_DEFAULT' in s:
    print('rith _actuator: file default already there')
elif old in s:
    if not os.path.exists(p + '.pre_default'):
        io.open(p + '.pre_default', 'w', encoding='utf-8').write(s)
    new = ('_XT_BRAKE_ENV = _os.environ.get(\"XT_LEG_BRAKE\", \"\")\n'
           'if not _XT_BRAKE_ENV:\n'
           '    try:\n'
           '        with open(_os.path.expanduser(\"~/claude_stab/LEG_BRAKE_DEFAULT\")) as _f:\n'
           '            _XT_BRAKE_ENV = _f.read().strip()\n'
           '    except OSError:\n'
           '        pass\n'
           '_XT_BRAKE_MIRROR = _XT_BRAKE_ENV == \"mirror\"')
    io.open(p, 'w', encoding='utf-8').write(s.replace(old, new))
    print('rith _actuator: file default added')
else:
    print('rith _actuator: line not found'); raise SystemExit(1)
PYEOF
echo mirror > LEG_BRAKE_DEFAULT; cd rith/scripts && ~/venvs/dhav/bin/python -c 'import _actuator as a; print(\"rith brake mirror =\", a._XT_BRAKE_MIRROR)'; cd ~/claude_stab; rm -rf ckpt/pkg_m3f_2380_c70; cp -r ckpt/pkg_m3_2380_c70 ckpt/pkg_m3f_2380_c70; ls ckpt/pkg_m3f_2380_c70 | tr '\n' ' '" || { echo "setup failed"; exit 1; }
L=m3f_2380; P=pkg_m3f_2380_c70
mc "cd claude_stab; tmux new-session -d -s claude_p1 \"bash tools/p1_posture.sh e6_2000=\$PWD/ckpt/pkg_e6_2000_c70/model_jit.pt $L=\$PWD/ckpt/$P/model_jit.pt\"" || exit 1
sleep 20
bash p1_posture.sh fetch > /dev/null; cp p1_posture.txt p1_$L.txt; grep -a "$L" p1_$L.txt | cut -c1-240
bash e_yaw.sh $L e6_2000=pkg_e6_2000_c70 $L=$P > /dev/null 2>&1; grep -a "$L" ey_$L.txt | cut -c1-60
bash y_mid.sh s3g p2_2160=pkg_p2_2160_c70 $L=$P > s3g_ym_m3f.txt 2>&1; grep -a "$L" s3g_ym_m3f.txt | cut -c1-60
bash p3_brake.sh s3 p2_2160=pkg_p2_2160_c70 $L=$P > s3g_brake_m3f.txt 2>&1; sed -n "/== $L/,\$p" s3g_brake_m3f.txt | cut -c1-200 | head -7
mc "rm -f claude_stab/LEG_BRAKE_DEFAULT; grep -l 'XT_LEG_BRAKE=mirror' -r claude_stab/speed --include=*.log 2>/dev/null | grep -c m3f; ls claude_stab/LEG_BRAKE_DEFAULT 2>&1 | tail -c 30"
echo CHAIN90_DONE > chain90_done.txt; echo CHAIN90_DONE
