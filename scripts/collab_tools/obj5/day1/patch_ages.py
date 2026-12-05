"""Day 1 (5 Dec, sim2real plan 263): target-delivery trace for eval_obj4.py (evaluator copy). Default-off additions:
  - every queued target carries its birth physics step; the timeseries gets
      tgt_age_ms  age of the target the PD law is using at each policy tick (before the new one is queued)
      tick_miss   1 if this tick's target was not delivered (random XT_TICKMISS_P or scripted)
  - XT_TICKMISS_AT="t[:n],t[:n],..."  scripted misses: at the first policy tick with profile time >= t, skip n
    consecutive deliveries (default 1). Combine with --latency-ms for "base delay + misses at chosen phases".
Nothing changes when XT_TICKMISS_AT is unset (the age log is passive).
Usage: python patch_ages.py <scripts dir>"""
import os
import sys

p = os.path.join(sys.argv[1], "eval_obj4.py")
s = open(p, encoding="utf-8").read()
assert "tgt_age_ms" not in s, "already patched"
rep = [
    # log keys
    ('"progress", "pushing", "mu", "target_clipped", "latency_ms")',
     '"progress", "pushing", "mu", "target_clipped", "latency_ms", "tgt_age_ms", "tick_miss")'),
    # scripted-miss state next to the random-miss state
    ("    _tm_n = 0\n",
     "    _tm_n = 0\n"
     "    _tm_at = [(float(v.split(':')[0]), int(v.split(':')[1]) if ':' in v else 1)\n"
     "              for v in os.environ.get(\"XT_TICKMISS_AT\", \"\").split(\",\") if v]\n"
     "    _tm_left = 0\n"
     "    _ctrl_born = 0\n"),
    # delivery: random or scripted miss, birth step stored with the target
    ("            if _tm_p > 0.0 and _tm_rng.uniform() < _tm_p:   # 5 Dec: missed tick -> previous target held\n"
     "                _tm_n += 1\n"
     "            else:\n"
     "                pending.append((last_apply, targets))\n",
     "            while _tm_at and tp >= _tm_at[0][0]:\n"
     "                _tm_left += _tm_at.pop(0)[1]\n"
     "            log[\"tgt_age_ms\"].append((step - _ctrl_born) * sim_dt * 1e3)\n"
     "            if _tm_left > 0 or (_tm_p > 0.0 and _tm_rng.uniform() < _tm_p):   # missed tick -> previous target held\n"
     "                _tm_left = max(0, _tm_left - 1)\n"
     "                _tm_n += 1\n"
     "                log[\"tick_miss\"].append(1)\n"
     "            else:\n"
     "                pending.append((last_apply, targets, step))\n"
     "                log[\"tick_miss\"].append(0)\n"),
    ("        while pending and pending[0][0] <= step:\n"
     "            ctrl_targets = pending.popleft()[1]\n",
     "        while pending and pending[0][0] <= step:\n"
     "            _a, ctrl_targets, _ctrl_born = pending.popleft()\n"),
]
for a, b in rep:
    assert s.count(a) == 1, (a[:60], s.count(a))
    s = s.replace(a, b)
assert s.count("pending.append(") == 1, s.count("pending.append(")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
