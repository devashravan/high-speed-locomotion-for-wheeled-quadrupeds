"""Resume check for CleanScratch-1: write a checkpoint with a hand-made curriculum state (unequal caps, yaw cap, turn
budget, payload tier, held push / randomisation scales, random terrain rows), to be resumed with cs_run.sh; then
compare what the resumed run logged with it. Usage (Mars):
  cs_resume_edit.py edit  <run dir>/model_5.pt            -> writes model_5_edit.pt beside it
  cs_resume_edit.py check <resumed run's log file>"""
import re
import sys

import torch

WANT = {"cap/flat": 3.25, "cap/random_rough": 2.0, "cap/obstacles": 1.75, "cap/payload": 1.0, "yaw_cap": 1.25,
        "a_lat": 2.5, "push_scale": 0.25, "dr_scale": 0.4, "hold/flat": 3.0}

if sys.argv[1] == "edit":
    path = sys.argv[2]
    c = torch.load(path, map_location="cpu", weights_only=False)
    st = c["xt_curriculum"]["_xt_speed_cs"]
    for name, cap in (("flat", 3.25), ("random_rough", 2.0), ("obstacles", 1.75), ("payload", 1.0)):
        st["exams"][name]["cap"] = cap
    st["peak"] = 3.25
    st["yaw"]["cap"], st["turn"]["a_lat"], st["ptier"]["tier"] = 1.25, 2.5, 2.0
    st["dist"] = {"push": 0.25, "dr": 0.4}
    keys = sorted(st["exams"]["flat"])
    print("exam keys:", keys)
    assert {"rc", "xfail", "x10"} <= set(keys) and {"rc", "up"} <= set(st["ptier"]["sum"])
    lv = c["xt_terrain"]["terrain_levels"]
    g = torch.Generator().manual_seed(7)
    c["xt_terrain"]["terrain_levels"] = torch.randint(0, 6, lv.shape, generator=g).to(lv.dtype)
    print("rows: mean %.3f max %d" % (float(c["xt_terrain"]["terrain_levels"].float().mean()),
                                      int(c["xt_terrain"]["terrain_levels"].max())))
    print("stand optimiser saved:", "stand_optimizer_state_dict" in c)
    torch.save(c, path.replace(".pt", "_edit.pt"))
else:
    log = open(sys.argv[2], encoding="utf-8", errors="replace").read()
    first = log.split("Learning iteration")[1] if "Learning iteration" in log else log
    bad = 0
    for key, want in WANT.items():
        m = re.search(r"cs_speed/%s:\s*([-0-9.eE]+)" % re.escape(key), first)
        got = float(m.group(1)) if m else None
        ok = got is not None and abs(got - want) < 1e-3
        bad += not ok
        print(("ok   " if ok else "BAD  ") + f"{key}: {got} (want {want})")
    m = re.search(r"cs_terrain_levels/mean:\s*([-0-9.eE]+)", first)
    print("terrain row mean in the first resumed update:", m.group(1) if m else None, "(the edited mean is printed by 'edit')")
    for pat in ("restored speed-curriculum state", "full resume from", "Traceback", "exit "):
        print(pat, "->", len(re.findall(pat, log)))
    print("RESUME OK" if not bad else f"{bad} VALUES WRONG")
