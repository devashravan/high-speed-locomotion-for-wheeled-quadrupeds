#!/usr/bin/env bash
# Local, read-only: how the battery's turning cases (max_left, max_right, max_three) are commanded, and the heading-hold
# yaw limit.
cd "D:/inter iit/collab/tools"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab/rith/scripts; grep -n "max_left\|max_right\|max_three\|half_left\|turn_left_out" eval_scenario_dhav1w.sh | cut -c1-200 | head -8; grep -n "heading-wz-max\|heading_wz_max\|heading-gain" eval_scenario_dhav1w.py | cut -c1-200 | head -5'
