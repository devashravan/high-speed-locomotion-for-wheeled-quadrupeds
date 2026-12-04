#!/usr/bin/env bash
# Laptop: rebuild the m34 sources from the .pre_m27 bases with the setup's patch chain (must match the live Mars files),
# then apply the m35 patches on top and byte-compile.
cd "/d/inter iit/collab/obj5"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
T=m34src/t; mkdir -p $T
"$PY" patch_m28.py m34src/env_pre_m27.py $T/e28.py m34src/bc_pre_m27.py $T/b28.py
"$PY" patch_m30.py $T/e28.py $T/e30.py
"$PY" patch_m31.py $T/e30.py $T/e31.py
"$PY" patch_m34.py $T/e31.py $T/e34.py
"$PY" patch_m29.py $T/b28.py $T/b29.py
"$PY" patch_m32.py $T/b29.py $T/b32.py
md5sum $T/e34.py m34src/env_m34.py $T/b32.py m34src/bc_m34.py
"$PY" patch_m35.py $T/e34.py $T/e35.py
"$PY" patch_m35b.py $T/b32.py $T/b35.py
"$PY" -m py_compile $T/e35.py && echo "env compiles"
"$PY" -m py_compile $T/b35.py && echo "bc compiles"
diff $T/b32.py $T/b35.py | head -120
