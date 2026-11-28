#!/usr/bin/env bash
cd $HOME/claude_stab
df -h / | tail -1
echo "--- claude_stab top level (MB)"; du -sm * 2>/dev/null | sort -rn | head -12
echo "--- speed (MB)"; du -sm speed/* 2>/dev/null | sort -rn | head -40
echo "--- speed/deva_sweep (MB)"; du -sm speed/deva_sweep/* 2>/dev/null | sort -rn | head -30
echo "--- speed/hs_measured (MB)"; du -sm speed/hs_measured/* 2>/dev/null | sort -rn | head -15
echo "--- run folders (MB)"; du -sm logs/him_rsl_rl/mjlab/dhav1w/highspeed/* 2>/dev/null | sort -rn | head -25
echo "--- ckpt (MB)"; du -sm ckpt | tail -1; ls ckpt | wc -l
