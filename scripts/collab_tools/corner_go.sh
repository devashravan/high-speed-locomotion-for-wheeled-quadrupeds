#!/usr/bin/env bash
cd "D:/inter iit/collab/tools"
bash push_tools.sh corner_tq.py > /dev/null
bash mars_cmd.sh 'cd claude_stab/rith; ~/venvs/dhav/bin/python ../tools/corner_tq.py ../ckpt/pkg_b1d_1076_c70/model_jit.pt ../speed/c1p_b1d_1076/P__cFL__bars__s0 ../speed/c1p_b1d_1076/P__c0__bars__s3 2>&1 | grep -v "^\[" | tail -9; ls ../speed/corner_b1d_1076 ../speed/corner_c1p1_1185 2>/dev/null | grep -c log'
