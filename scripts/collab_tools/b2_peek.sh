#!/usr/bin/env bash
cd $HOME/claude_stab; RN=$1
head -1 $RN.log; grep -a -A15 Traceback $RN.log | head -25
grep -a "Learning iteration" $RN.log | tail -1
grep -a "b2_win_abs\|b2_fast_share\|b2_vx_at_push\|  b2_\|b1_contact_fail\|jbc_rmse_non_legs" $RN.log | tail -12
