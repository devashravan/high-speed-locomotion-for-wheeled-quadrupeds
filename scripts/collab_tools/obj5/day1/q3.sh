cd ~/claude_stab/obj5; date; cat day1/d1b_check.done 2>/dev/null
for f in qA_d1b qA_m38 fr_d1b fr_m38_7296 fr_m36b_6997; do
  [ -f hw2/$f.jsonl ] || continue; echo "## $f"; ~/venvs/dhav/bin/python hw2_sweep_new.py report hw2/$f.jsonl 2>&1 | grep -v "^$" | grep -v "^==" | grep -v drift1040; done
~/venvs/dhav/bin/python - <<'EOF'
import json, collections, os
for fn in ("zero5_sk_d1b.json", "zero5_sk_m38.json"):
    if not os.path.exists(fn): print(fn, "not yet"); continue
    d = json.load(open(fn)); c = collections.defaultdict(list)
    for r in d: c[r["cell"]].append(r)
    print(fn, "  ".join("%s %d/%d v%.2f" % (k, sum(not r["ok"] for r in v), len(v), sum(r.get("v_mean") or 0 for r in v) / len(v)) for k, v in sorted(c.items())))
EOF
