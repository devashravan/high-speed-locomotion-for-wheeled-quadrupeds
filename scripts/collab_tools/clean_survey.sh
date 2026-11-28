#!/usr/bin/env bash
# Read-only survey before clearing space: Mars ~/claude_stab (only our folder) and the local repo's runs/ folder.
cd "D:/inter iit/collab/tools"
{
echo "######## MARS ~/claude_stab"
XT_HOST=mars bash mars_cmd.sh 'cd claude_stab; df -h / | tail -1; du -sh . 2>/dev/null; echo "--- top level"; du -sm * 2>/dev/null | sort -rn | head -14; echo "--- speed/ (eval outputs)"; du -sm speed/* 2>/dev/null | sort -rn | head -30; echo "--- training runs (MB, number of .pt)"; for d in logs/him_rsl_rl/mjlab/dhav1w/highspeed/*/; do echo "$(du -sm $d | cut -f1) $(ls $d | grep -c "[.]pt$") $(basename $d)"; done | sort -rn | head -45; echo "--- ckpt/"; du -sm ckpt 2>/dev/null; ls ckpt | wc -l; echo "--- other big dirs"; du -sm tb_cs rith 2>/dev/null; ls *.tar *.tgz *.zip 2>/dev/null | head'
echo
echo "######## LOCAL repo runs/"
cd "D:/inter iit/high-speed-locomotion-for-wheeled-quadrupeds"
git branch --show-current; git remote -v | head -2
echo "--- tracked files under runs/ (count, MB) per top folder"
git ls-files runs | awk -F/ '{print $2}' | sort | uniq -c | sort -rn | head -60
echo "--- size on disk per runs/ entry (MB), with tracked-file count"
for d in runs/*; do n=$(git ls-files "$d" | wc -l); echo "$(du -sm "$d" | cut -f1) MB  tracked $n  $(date -r "$d" +%Y-%m-%d)  $d"; done | sort -rn | head -80
echo "--- is HEAD pushed"
git status -sb | head -1; git log --oneline -1; git branch -r --contains HEAD 2>/dev/null | head -3
echo "--- other big top-level folders in the repo (MB)"
du -sm * .[a-z]* 2>/dev/null | sort -rn | head -12
} > clean_survey.txt 2>&1
wc -l clean_survey.txt
