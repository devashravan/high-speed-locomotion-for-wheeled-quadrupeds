"""One-off patch (26 Nov) of the LOCAL evaluator copy D:/inter iit/rith-eval-local: optional scripted-trot takeover
(scripts/trot_takeover.py) when XT_TROT=1. Default behaviour unchanged."""
p = r"D:\inter iit\rith-eval-local\scripts\eval_scenario_dhav1w.py"
s = open(p, encoding="utf-8").read()
if "TrotTakeover" in s:
    print("already patched")
    raise SystemExit
a = "    wall_start = time.perf_counter()\n    sim_anchor = data.time\n    step = 0\n    while step < max_steps:\n"
assert s.count(a) == 1
s = s.replace(a, "    _trot = None\n    if os.environ.get(\"XT_TROT\", \"0\") == \"1\":\n"
                 "        from trot_takeover import TrotTakeover\n"
                 "        _trot = TrotTakeover(model, drv.POLICY_JOINT_NAMES)\n" + a, 1)
b = "            targets = targets.copy()\n            targets[act_joint] = clipped_t\n"
assert s.count(b) == 1
s = s.replace(b, b + "            if _trot is not None:\n                _trot.maybe_start(data, tp)\n"
                     "                if _trot.active:\n                    targets = _trot.targets(data, targets)\n", 1)
open(p, "w", encoding="utf-8").write(s)
print("patched")
