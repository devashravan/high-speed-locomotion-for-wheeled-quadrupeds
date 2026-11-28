#!/usr/bin/env bash
# Local: build the cap-only wrapper (wheel requests <= 90 % of the line, fade from 38 rad/s, NO leg offsets) on 1528,
# wait for the running battery chain to finish, then run the battery on the labels given (default: the cap-only
# wrapper). It answers: is it the wheel cap or the leg shift that costs obstacle cases?
# Usage: gate_after.sh [<label>=<package dir> ...]
cd "D:/inter iit/collab/tools"
bash mars_cmd.sh 'cd claude_stab; C=$PWD/ckpt; S=$C/pkg_2026-11-28_01-35-09_d2g_1528_c70; P=$C/pkg_ws_a90f38; mkdir -p $P; rm -rf $P/params; cp -r $S/params $P/; ~/venvs/dhav/bin/python -W ignore tools/gov95.py $S/model_jit.pt $P/model_jit.pt 0.10 measured wheels 38.0 0 0 0 0 | tail -1'
for i in $(seq 1 200); do bash mars_cmd.sh 'tmux has-session -t =claude_d12 2>/dev/null' || break; sleep 30; done
bash gate_chain.sh start ${@:-w_a90f38=pkg_ws_a90f38}
