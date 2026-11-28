"""One-off patch (26 Nov): linear blend from the policy's targets to the scripted trot over XT_TROT_BLEND seconds
(default 0 = hard switch)."""
p = r"D:\inter iit\rith-eval-local\scripts\trot_takeover.py"
s = open(p, encoding="utf-8").read()
if "XT_TROT_BLEND" in s:
    print("already patched")
    raise SystemExit
s = s.replace('        self.t0_min = float(os.environ.get("XT_TROT_T0", "2.0"))\n',
              '        self.t0_min = float(os.environ.get("XT_TROT_T0", "2.0"))\n'
              '        self.blend = float(os.environ.get("XT_TROT_BLEND", "0"))\n', 1)
s = s.replace("        out = targets.copy()\n        for li, leg in enumerate(LEGS):",
              "        out = targets.copy()\n        pol = targets.copy()\n        for li, leg in enumerate(LEGS):", 1)
s = s.replace("            out[self.idx[f\"{leg}_hip_joint\"]] = fb_h\n        return out\n",
              "            out[self.idx[f\"{leg}_hip_joint\"]] = fb_h\n"
              "        if self.blend > 0:\n"
              "            w = min(1.0, (data.time - self.t_start) / self.blend)\n"
              "            out = w * out + (1.0 - w) * pol\n"
              "        return out\n", 1)
open(p, "w", encoding="utf-8").write(s)
print("patched", s.count("self.blend"))
