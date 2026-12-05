"""Real-robot plan (5 Dec): missed control ticks in an evaluator (copy). Env XT_TICKMISS_P = p: at each 50 Hz policy tick,
with probability p the new targets are NOT delivered (the drive keeps the previous target one more tick, as when the
host misses a cycle); XT_TICKMISS_SEED seeds its own random stream (the evaluator's other random draws are unchanged).
Combine with --latency-ms 6 (or 10) for "Pi inference ~6 ms + rare missed ticks". Unset = unchanged.
Usage: python patch_tickmiss.py <scripts dir>"""
import os, sys
p = os.path.join(sys.argv[1], "eval_obj4.py")
s = open(p, encoding="utf-8").read()
assert "XT_TICKMISS" not in s
a = "            pending.append((last_apply, targets))\n"
b = ("            if _tm_p > 0.0 and _tm_rng.uniform() < _tm_p:   # 5 Dec: missed tick -> previous target held\n"
     "                _tm_n += 1\n"
     "            else:\n"
     "                pending.append((last_apply, targets))\n")
a2 = "    wall_start = time.perf_counter()\n"
b2 = ("    _tm_p = float(os.environ.get(\"XT_TICKMISS_P\", \"\") or 0.0)\n"
      "    _tm_rng = np.random.default_rng(int(os.environ.get(\"XT_TICKMISS_SEED\", \"0\") or 0) + 99991)\n"
      "    _tm_n = 0\n" + a2)
assert s.count(a) == 1 and s.count(a2) == 1, (s.count(a), s.count(a2))
s = s.replace(a, b).replace(a2, b2)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
