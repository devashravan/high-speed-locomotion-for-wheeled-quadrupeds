#!/usr/bin/env bash
# Free Mars disk (26 Nov, the team lead: "clear mars disk space"). Deletes ONLY raw per-run evaluator output folders under
# ~/claude_stab/speed (timeseries .npz, plots, per-run json) — every result is summarised in speed/*.txt, which stay.
# Keeps: all speed/*.txt / *.json files at the top level, videos*, obs_bank_395.pt, deva_sweep (not mine to judge),
# and the folders the running tools still write into (r3d1_fix, ja_*, rtp_ja are small and regenerable anyway).
cd $HOME/claude_stab/speed || exit 1
KEEP="videos videos_a20d370 deva_sweep"
echo "before: $(df -h ~ | tail -1)"
for d in */; do
  d=${d%/}
  case " $KEEP " in *" $d "*) echo "keep $d"; continue ;; esac
  rm -rf "$d"
done
echo "after:  $(df -h ~ | tail -1)"
ls -d */ 2>/dev/null
