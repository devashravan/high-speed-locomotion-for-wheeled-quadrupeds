#!/usr/bin/env bash
# Local (30 Nov; the team lead: "prepare the updated submission folder with model s3d_2270 ... push it to own fast").
# One commit on own-fast, pushed to origin/own-fast: submission/{final.pt, final_weights.pt, deploy.yaml, agent.yaml,
# MODEL_CARD.md} for s3d @2270, scripts/export_final.py (xTerra's file from origin/main, unchanged, so that the
# "--check" line of the card works on this branch) and a note in CHANGES.md.
# Usage: own_fast_sub.sh dry | go ["commit subject"]
set -u
MODE=${1:-dry}; SUBJ=${2:-"submission: s3d 2270 (6.14 m/s peak) with its model card"}
W="/d/inter iit/own-fast"; T="/d/inter iit/collab/tools"
PY="/d/inter iit/high-speed-locomotion-for-wheeled-quadrupeds/.venv/Scripts/python.exe"
cd "$W" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "own-fast" ] || { echo "not on own-fast"; exit 1; }
git fetch -q origin own-fast
[ "$(git rev-list --count HEAD..origin/own-fast)" = "0" ] || { echo "origin/own-fast has new commits - stopping"; exit 1; }
cp "$T/_main_export_final.py" scripts/export_final.py
git show origin/main:scripts/export_final.py | cmp -s - scripts/export_final.py && echo "export_final.py identical to origin/main" || echo "export_final.py DIFFERS from origin/main (line endings?)"
cmp -s submission/final.pt runs/s3d_2270/model_2270_jit.pt && cmp -s submission/final_weights.pt runs/s3d_2270/model_2270.pt || { echo "submission files are not the s3d 2270 files"; exit 1; }
"$PY" scripts/export_final.py --check submission/final.pt 2>&1 | tail -1
for f in final.pt final_weights.pt deploy.yaml agent.yaml; do
  h=$(sha256sum "submission/$f" | cut -c1-64); grep -q "$h" submission/MODEL_CARD.md && echo "sha256 in the card matches $f" || { echo "sha256 of $f is NOT in the card"; exit 1; }
done
N=$(grep -ciE "\b(the team lead|teammate A|teammate B|teammate C|a teammate|a teammate|ub|the organiser)\b|narmety|@gmail\.com|\biit\b|4389|[A-Za-z]:[\\/]|/home/" submission/MODEL_CARD.md submission/deploy.yaml submission/agent.yaml | awk -F: '{s+=$2} END {print s}')
echo "name hits in the submission text files: $N"; [ "$N" = "0" ] || exit 1
if ! grep -q "submission/ = s3d @2270" CHANGES.md; then
  printf '\n**submission/ = s3d @2270 (30 Nov).** `final.pt` = `runs/s3d_2270/model_2270_jit.pt`, `final_weights.pt` = `model_2270.pt`,\n`deploy.yaml` (forward limit 7.0) and `agent.yaml` of the same run, `MODEL_CARD.md` in the format of the baseline card.\n`scripts/export_final.py` is the file of the main branch, unchanged; its `--check` passes (obs 360 -> action 16).\n' >> CHANGES.md
fi
git status --porcelain | grep -v "ANONYMISE_REPORT" | cut -c1-90
if [ "$MODE" != go ]; then echo "DRY RUN: nothing committed"; exit 0; fi
git add submission/final.pt submission/final_weights.pt submission/deploy.yaml submission/agent.yaml submission/MODEL_CARD.md scripts/export_final.py CHANGES.md || exit 1
[ "$(git diff --cached --name-only --diff-filter=D | wc -l)" = "0" ] || { echo "deletions got staged - stopping"; exit 1; }
git commit -q -m "$SUBJ" \
  -m "final.pt = TorchScript policy of run s3d, iteration 2270 (360 -> 16); final_weights.pt = the raw checkpoint of the same iteration; deploy.yaml (forward command limit 7.0, gains and actuator values unchanged) and agent.yaml of that run; MODEL_CARD.md in the baseline card's format with the measured command sweep, dash and obstacle numbers and the known limitations. scripts/export_final.py: the main branch's file, for the card's --check line." \
  -m "Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>" || { echo "COMMIT FAILED"; exit 1; }
OUT=$(git push origin own-fast 2>&1); RC=$?; echo "$OUT" | tail -2
[ "$RC" = "0" ] || { echo "PUSH FAILED (exit $RC)"; exit 1; }
git fetch -q origin own-fast
git log --oneline -2; echo "ahead $(git rev-list --count origin/own-fast..HEAD) behind $(git rev-list --count HEAD..origin/own-fast)"
echo OWN_FAST_SUB_DONE
