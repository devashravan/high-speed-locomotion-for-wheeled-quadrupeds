cd ~/claude_stab/obj5; date
ls zero5_*m40* 2>/dev/null
~/venvs/dhav/bin/python - <<'EOF'
import json, collections, glob
for fn in sorted(glob.glob("zero5_sk_m40*.json")) + ["zero5_sk_m38.json", "zero5_sk_m39.json"]:
    try: d = json.load(open(fn))
    except Exception as e: print(fn, e); continue
    c = collections.defaultdict(list)
    for r in d: c[r["cell"]].append(r)
    print(fn, "  ".join("%s %d/%d v%.2f" % (k, sum(not r["ok"] for r in v), len(v), sum(r.get("v_mean") or 0 for r in v) / len(v)) for k, v in sorted(c.items())))
EOF
for s in sw_m40_7296 sw_m40k_7296; do echo "## $s"; find ~/claude_stab/speed/hs_measured/$s -name "*.md" | head -1 | xargs cat 2>/dev/null | head -20; done
