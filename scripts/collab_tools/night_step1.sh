#!/usr/bin/env bash
# Local chain (one evaluator batch at a time): d6b gait screen (1650, 1770 vs 1528), then the wheel price list.
cd "D:/inter iit/collab/tools"
bash d20_gait_d6a.sh d6b 1650 1770 > night_d6b_gait.txt 2>&1
echo "D6B_GAIT_DONE $(grep -c . night_d6b_gait.txt)"
bash p2_wheels.sh > night_p2_wheels.txt 2>&1
echo "P2_WHEELS_DONE $(grep -c . night_p2_wheels.txt)"
