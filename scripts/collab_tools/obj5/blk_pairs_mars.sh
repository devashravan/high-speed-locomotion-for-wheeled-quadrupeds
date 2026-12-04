#!/usr/bin/env bash
# Laptop: self-contact pairs / first time of the failing blocks10 runs of m36a @6900 and m35 @6698 (Mars metrics.json).
K="$HOME/.ssh/mars_claude"; M="mars@10.61.0.192"
ssh -T -i "$K" $M 'cd claude_stab/obj5/z5_runs; python3 - <<EOF
import glob, json, collections
for lab in ("m36a_6900", "x_m36a_6900", "m35_6698", "x_m35_6698"):
    cnt = collections.Counter()
    for p in sorted(glob.glob(lab + "/w*_blocks10_s*/**/metrics.json", recursive=True)):
        m = json.load(open(p)); c = m.get("contacts", {}); mm = m.get("metrics", m)
        if mm.get("self_collision") or c.get("self_pairs"):
            pairs = c.get("self_pairs") or {}
            keys = list(pairs.keys()) if isinstance(pairs, dict) else [str(x) for x in pairs]
            for k in keys:
                a = "|".join(sorted(s.split("_collision")[0] for s in k.replace(" ", "").split("|")))
                cnt[a] += 1
            print(lab, p.split("/")[1], "first", mm.get("self_collision_first_s"), keys[:4])
    print("==", lab, dict(cnt.most_common(8)))
EOF'
