#!/usr/bin/env bash
# Local: free Mars disk space taken by tonight's OWN evaluation leftovers (only under ~/claude_stab/speed, only folders
# this session created tonight and whose tables / plots are already on the laptop). Prints free space before / after.
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab/speed; df -Pm / | awk "NR==2 {print \$4 \" MB free before\"}"; du -sm hs_measured d17 d20_* d1 2>/dev/null | sort -n | tail -8; rm -rf hs_measured/p0_* hs_measured/p2_* hs_measured/ws_* d17 d20_d6a* d20_d6b*; find d1 -maxdepth 1 -type d \( -name "d18_*" -o -name "d19_*" -o -name "p2_*" -o -name "ws_*" \) -exec rm -rf {} +; find d1 -name timeseries.npz -path "*F__*" ! -path "*d2g013509_1528*" -newermt "2026-11-28 03:00" -delete 2>/dev/null; df -Pm / | awk "NR==2 {print \$4 \" MB free after\"}"'
