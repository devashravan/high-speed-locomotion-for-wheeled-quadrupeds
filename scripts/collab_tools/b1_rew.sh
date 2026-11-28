#!/usr/bin/env bash
cd $HOME/claude_stab
echo "--- reward table (name | weight) from b1a.log"
awk '/Active Reward Terms/{f=1} f&&/\|/{print} /Active Termination Terms/{f=0}' b1a.log | head -80 | cut -c1-80
echo "--- last iteration: Mean reward / episode length / all Episode_Reward and Episode_Termination lines"
N=$(grep -a -n "Learning iteration" b1a.log | tail -1 | cut -d: -f1)
tail -n +$N b1a.log | grep -a "Mean reward\|Mean episode length\|Episode_Reward\|Episode_Termination\|Mean value\|value function" | cut -c1-90
