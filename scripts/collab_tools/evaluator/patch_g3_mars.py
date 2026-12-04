"""Mars: add the env-gated gear-3 takeover hook (XT_G3=<json>) to an evaluator COPY (4 Dec). With XT_G3 unset nothing
changes. Usage: python patch_g3_mars.py <scripts dir of the copy>"""
import os, sys
p = os.path.join(sys.argv[1], "eval_obj4.py")
s = open(p, encoding="utf-8").read()
assert "XT_G3" not in s, "already patched"
a1 = "    wall_start = time.perf_counter()\n"
b1 = ('    _g3 = None\n'
      '    if os.environ.get("XT_G3"):              # 4 Dec gear-3 rig: scripted pattern takeover (g3_takeover.py)\n'
      '        from g3_takeover import G3Takeover\n'
      '        _g3 = G3Takeover(model, drv.POLICY_JOINT_NAMES)\n' + a1)
a2 = "            # ---- actuator latency: the new targets take effect `lag` later ----\n"
b2 = ('            if _g3 is not None:\n'
      '                _g3.maybe_start(data, tp)\n'
      '                if _g3.active:\n'
      '                    targets = _g3.targets(data, targets)\n' + a2)
assert s.count(a1) == 1 and s.count(a2) == 1, (s.count(a1), s.count(a2))
s = s.replace(a1, b1).replace(a2, b2)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", p)
