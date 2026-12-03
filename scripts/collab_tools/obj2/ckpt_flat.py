"""Flat panel (spanel cells) for trained checkpoint packages. Usage: python ckpt_flat.py tag=pkg [...] (seeds 0-2)"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
import spanel
jobs = [(a.split("=", 1)[0], a.split("=", 1)[1], c, s) for a in sys.argv[1:] for c in spanel.CELLS for s in (0, 1, 2)]
with ThreadPoolExecutor(spanel.JOBS) as ex:
    runs = list(ex.map(spanel._run, jobs))
json.dump({"runs": runs, "tags": [j[0] for j in jobs]}, open("ckpt_flat.json", "w"), indent=1)
print("saved ckpt_flat.json")
