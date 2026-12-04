"""Print self-collision facts and the self-contact pairs from evaluator metrics.json files.
Usage: python sc_pairs.py <glob> [<glob> ...]   (globs relative to collab/obj5, searched recursively for metrics.json)"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for g in sys.argv[1:]:
    for p in sorted(glob.glob(os.path.join(HERE, g, "**", "metrics.json"), recursive=True)):
        m = json.load(open(p))
        c = m.get("contacts", {})
        print(os.path.relpath(p, HERE))
        print(f"   self_collision={m.get('self_collision')} total_s={m.get('self_collision_s')} first_s={m.get('self_collision_first_s')}")
        print(f"   pairs={c.get('self_pairs')} min_clear={c.get('min_clearance_pair')}")
