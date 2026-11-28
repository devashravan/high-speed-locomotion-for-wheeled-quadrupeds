#!/usr/bin/env bash
# Local: what takes the space in ~/claude_stab on Mars (only my own folder; nothing is deleted here). -> tools/p3_du.txt
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; df -Pm / | awk "NR==2 {print \$4 \" MB free\"}"; du -sm . 2>/dev/null; echo TOP; du -sm * 2>/dev/null | sort -rn | head -14; echo CKPT; du -sm ckpt/* 2>/dev/null | sort -rn | head -40; echo RUNS; du -sm logs/him_rsl_rl/mjlab/dhav1w/highspeed/* 2>/dev/null | sort -rn | head -30; echo SPEED; du -sm speed/* 2>/dev/null | sort -rn | head -12' > p3_du.txt 2>&1
wc -l p3_du.txt
