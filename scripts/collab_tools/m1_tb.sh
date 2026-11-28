#!/usr/bin/env bash
# Training series of the Plan M trial (read-only).
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; R=$(ls -d logs/him_rsl_rl/mjlab/dhav1w/highspeed/*_m1a | tail -1); ~/venvs/dhav/bin/python tools/c1_tb_series.py $R Loss/w2a_beta Loss/w2a_teacher_env_frac Loss/m_loaded_frac Loss/m_teacher_gap_loaded Loss/m_bc_unl Loss/m_bc_load Loss/m_abs_unl_legs Loss/m_abs_unl_wheels Loss/m_abs_load_legs Loss/m_abs_load_wheels Loss/m_grad_norm 2>&1 | cut -c1-250; grep -a "loaded_falls/\|loaded_episodes/" m1a.log | grep -v fast | cut -c1-90 | awk "{k=\$1; a[k]=a[k] \" \" \$2} END{for(k in a) print k a[k]}" | sort' > m1_tb.txt 2>&1
cat m1_tb.txt
