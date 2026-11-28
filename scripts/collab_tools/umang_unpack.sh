#!/usr/bin/env bash
# Unpack the teammate's model into its own folder and compare its deploy contract with YS3's.
R="D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/runs"
mkdir -p "$R/umang_a10"; cd "$R/umang_a10" || exit 1
unzip -o -q "C:/Users/acer/Desktop/umang-eval/a10_200.zip"
ls -la a10_200 a10_200/params
echo "--- deploy.yaml diff (a10 <  > ys3_620_c70)"
diff a10_200/params/deploy.yaml ../ys3_620_c70/params/deploy.yaml
echo "--- agent.yaml"
cat a10_200/params/agent.yaml
echo "--- env.yaml: task hints"
grep -n -i "task\|run_name\|terrain_type\|push\|force_range\|interval_range" a10_200/params/env.yaml | head -40
