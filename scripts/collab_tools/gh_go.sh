#!/usr/bin/env bash
cd $HOME/claude_stab
NS=${NS:-0} bash tools/gh_run.sh "$*"
