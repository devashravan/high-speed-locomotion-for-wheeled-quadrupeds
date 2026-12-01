#!/usr/bin/env bash
# Local: put the s3d @2270 policy into the submission folder of the own-fast worktree (no commit here) and print the
# facts the model card needs. final.pt = TorchScript policy, final_weights.pt = the raw training checkpoint (as
# xTerra's scripts/export_final.py does: a plain copy), deploy.yaml = the contract every screen ran with, agent.yaml =
# runner config of the run. Check = xTerra's own "export_final.py --check" (copy fetched from origin/main).
set -u
W="/d/inter iit/own-fast"; S="$W/submission"; R="$W/runs/s3d_2270"; T="/d/inter iit/collab/tools"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { echo "not on own-fast"; exit 1; }
cp "$R/model_2270_jit.pt" "$S/final.pt" && cp "$R/model_2270.pt" "$S/final_weights.pt" || exit 1
cp "$R/params/deploy.yaml" "$S/deploy.yaml" && cp "$R/params/agent.yaml" "$S/agent.yaml" || exit 1
ls -la "$S" | cut -c24-100
echo "--- xTerra's check:"
"$PY" "$T/_main_export_final.py" --check "$S/final.pt" 2>&1 | tail -3
echo "--- facts:"
"$PY" -W ignore "$T/sub_info.py" "$S" 2>&1 | tail -40
echo "--- command limits in deploy.yaml:"
grep -n -i -A14 "lin_vel_x\|command" "$S/deploy.yaml" | grep -v "^--$" | head -44
echo "--- names / paths in the four files:"
grep -n -i "soumil\|ub\|narmety\|arpit\|/home" "$S/deploy.yaml" "$S/agent.yaml" | head -5
echo SUB_BUILD_DONE
