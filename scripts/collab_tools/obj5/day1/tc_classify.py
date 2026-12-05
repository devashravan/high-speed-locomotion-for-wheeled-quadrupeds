"""Classify the 1482 scored cases of TEST_CASES_1508.md into REQUIRED / STRETCH / OUT by the team's stated scope.
Rules (5 Dec; the team lead's scope where he set it, else the PS / organiser numbers, else my stated assumption):
  OUT     = outside the deployment envelope: delay > 30 ms (the team lead), payload > 10 kg (PS), slope > 25 deg,
            obstacle > 10 cm (PS ~10 cm), W < 30, leg torque / battery / motor speed far below nominal, obs noise >= 3x,
            friction < 0.2, non-football surfaces (snow, sand, mud, gravel, cobbles ...).
  STRETCH = worst-case stress, nice to pass, not required: delay = 30 ms or drift to 25-30, kp / kd off by >= 15 %,
            wet grass mu 0.2-0.25, rolling > 0.015 m, obs noise 2x, W 30-32, slope 20-25 deg, raised (high-COM) payload,
            leg torque 0.75-0.8, motor speed < 0.9, wheel radius +-5 %, packet loss >= 5 % / double or burst misses,
            IMU vibration >= 0.6 / tilt > 2 deg, push > 250 N or on a leg link, mass off > 10 %, joint friction >= 0.5.
  REQUIRED = everything else."""
import re, collections
SRC = r"C:\Users\acer\Desktop\TEST_CASES_1508.md"
OUT = r"C:\Users\acer\Desktop\TEST_CASES_1508_scope.md"
BAD_SURF = {"snow_packed", "sand", "mud", "gravel", "gravel_fine", "cobblestone", "leaves", "wood_chips", "rubble",
            "farm_field", "clay_court", "brick_paving", "ridges", "ridges_diag", "ruts", "dirt_track"}
rows, sec = [], None
for line in open(SRC, encoding="utf-8"):
    if line.startswith("## "):
        sec = line[3:].split(" (")[0].strip()
    if line.startswith("| ") and not line.startswith("| #") and not line.startswith("| set"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 7 and c[0].isdigit():
            rows.append((sec, c))


def nums(pat, s):
    return [float(x) for x in re.findall(pat, s)]


def classify(cond, name, what):
    s = cond
    out, st = [], []
    d = nums(r"(?<!sensor )(?<!jump to )delay (\d+(?:\.\d+)?)(?:-\d+)? ms", s) + nums(r"delay \d+-(\d+) ms", s) \
        + nums(r"drifting delay \d+-(\d+) ms", s) + nums(r"delay jump to (\d+) ms", s)
    sd = nums(r"sensor delay ms (\d+(?:\.\d+)?)", s) + nums(r"sensor-delay-ms (\d+(?:\.\d+)?)", s) + nums(r"imu-delay-ms (\d+)", s)
    dmax = max(d) if d else 0.0
    tot = dmax + (max(sd) if sd else 0.0)
    if tot > 30: out.append(f"delay {tot:g} ms > 30")
    elif tot >= 25: st.append(f"delay {tot:g} ms (worst case)")
    for v in nums(r"payload (\d+(?:\.\d+)?) kg", s):
        if v > 10: out.append(f"payload {v:g} kg > 10")
    if "raised" in s and "payload" in s: st.append("raised (high-COM) payload")
    for v in nums(r"(?:ramp|incline|cross) (\d+(?:\.\d+)?) deg", s):
        if v > 25: out.append(f"slope {v:g} deg > 25")
        elif v >= 20: st.append(f"slope {v:g} deg")
    for v in nums(r"(?:uneven|blocks|bars|step|obstacles box|obstacles bumps|drop) (\d+(?:\.\d+)?) cm", s):
        if v > 10: out.append(f"obstacle {v:g} cm > 10")
    for v in nums(r"W (\d+(?:\.\d+)?) rad/s", s):
        if v < 30: out.append(f"wheel W {v:g} < 30")
        elif v < 33: st.append(f"wheel W {v:g} (below 33-35)")
    for v in nums(r"leg torque (\d+(?:\.\d+)?)", s) + nums(r"(?<!wheel )torque x (\d+(?:\.\d+)?)", s):
        if v < 0.75: out.append(f"leg torque x{v:g}")
        elif v < 0.85: st.append(f"leg torque x{v:g}")
    for v in nums(r"battery x (\d+(?:\.\d+)?)", s):
        if v < 0.85: out.append(f"battery x{v:g}")
    for v in nums(r"motor speed x (\d+(?:\.\d+)?)", s):
        if v < 0.85: out.append(f"motor speed x{v:g}")
        elif v < 0.9: st.append(f"motor speed x{v:g}")
    for v in nums(r"obs noise (\d+(?:\.\d+)?)x", s):
        if v >= 3: out.append(f"obs noise {v:g}x")
        elif v >= 2: st.append(f"obs noise {v:g}x")
    for v in nums(r"(?<!strip )(?<!split lanes )mu (\d+(?:\.\d+)?)", s) + nums(r"strip mu (\d+(?:\.\d+)?)", s) \
            + nums(r"split lanes mu (\d+(?:\.\d+)?)", s):
        if v < 0.2: out.append(f"friction {v:g} < 0.2")
        elif v < 0.3: st.append(f"wet grass mu {v:g}")
    for v in nums(r"kp x (\d+(?:\.\d+)?)", s):
        if abs(v - 1) >= 0.15: st.append(f"kp x{v:g}")
    for v in nums(r"kd x (\d+(?:\.\d+)?)", s):
        if abs(v - 1) >= 0.3: st.append(f"kd x{v:g}")
    for v in nums(r"gain spread (\d+(?:\.\d+)?)", s):
        if v >= 0.15: st.append(f"gain spread {v:g}")
    for v in nums(r"rolling m (\d+(?:\.\d+)?)", s):
        if v > 0.015: st.append(f"rolling {v:g} m")
    for v in nums(r"rolling Crr (\d+(?:\.\d+)?)", s):
        if v > 0.17: st.append(f"rolling Crr {v:g}")
    for v in nums(r"wheel radius x (\d+(?:\.\d+)?)", s):
        if abs(v - 1) >= 0.05: st.append(f"wheel radius x{v:g}")
    for v in nums(r"packet loss (\d+(?:\.\d+)?)", s):
        if v >= 0.05: st.append(f"packet loss {v:g}")
    if "miss_double" in s or "burst-loss" in s: st.append("double / burst misses")
    for v in nums(r"IMU vibration (\d+(?:\.\d+)?)", s):
        if v >= 0.6: st.append(f"IMU vibration {v:g}")
    for v in nums(r"IMU tilt deg (\d+(?:\.\d+)?)", s):
        if v > 2: st.append(f"IMU tilt {v:g} deg")
    for v in nums(r"push (\d+(?:\.\d+)?) N", s):
        if v > 250: st.append(f"push {v:g} N")
    if "push on " in s: st.append("push on a leg link")
    for v in nums(r"(?<!leg )mass x (\d+(?:\.\d+)?)", s) + nums(r"leg mass x (\d+(?:\.\d+)?)", s):
        if abs(v - 1) > 0.1: st.append(f"mass x{v:g}")
    for v in nums(r"joint friction \+N\.m (\d+(?:\.\d+)?)", s):
        if v >= 0.5: st.append(f"joint friction {v:g} N m")
    for v in nums(r"stale_obs (\d+(?:\.\d+)?)", s):
        if v > 1: st.append(f"stale obs {v:g}")
    for w in BAD_SURF:
        if re.search(r"(^|, )" + w + r"($|,)", s): out.append(f"surface {w}")
    if "wind N" in s: st.append("wind")
    if out: return "OUT", out + st
    if st: return "STRETCH", st
    return "REQUIRED", []


res = [(sec, c, *classify(c[4], c[1], c[3])) for sec, c in rows]
cnt = collections.Counter((sec, k) for sec, c, k, _ in res)
secs = list(dict.fromkeys(sec for sec, *_ in res))
why = collections.Counter(r.split(" ")[0] + " " + (r.split(" ")[1] if len(r.split(" ")) > 1 else "")
                          for _, _, k, rs in res if k != "REQUIRED" for r in rs)
with open(OUT, "w", encoding="utf-8") as f:
    f.write("# TEST_CASES_1508: which cases are required, stretch, or out of scope\n\n")
    f.write(__doc__.split("\n", 1)[1].replace("\n  ", "\n- ") + "\n\n")
    f.write("| set | required | stretch | out of scope | total |\n|---|---|---|---|---|\n")
    for s_ in secs:
        a, b, o = cnt[(s_, "REQUIRED")], cnt[(s_, "STRETCH")], cnt[(s_, "OUT")]
        f.write(f"| {s_} | {a} | {b} | {o} | {a + b + o} |\n")
    A = sum(v for (s_, k), v in cnt.items() if k == "REQUIRED"); B = sum(v for (s_, k), v in cnt.items() if k == "STRETCH")
    O = sum(v for (s_, k), v in cnt.items() if k == "OUT")
    f.write(f"| **total** | **{A}** | **{B}** | **{O}** | **{A + B + O}** |\n\n")
    for k in ("OUT", "STRETCH"):
        f.write(f"## {k} cases\n\n| # | case | set | reason | condition |\n|---|---|---|---|---|\n")
        for sec, c, kk, rs in res:
            if kk == k:
                f.write(f"| {c[0]} | {c[1]} | {sec} | {'; '.join(rs)} | {c[4]} |\n")
        f.write("\n")
print(A, B, O)
with open(OUT.replace(".md", "_summary.txt"), "w", encoding="utf-8") as f:
    for s_ in secs:
        f.write(f"{s_}: req {cnt[(s_, 'REQUIRED')]} stretch {cnt[(s_, 'STRETCH')]} out {cnt[(s_, 'OUT')]}\n")
    f.write(f"total req {A} stretch {B} out {O}\n")
    for r, v in why.most_common(40):
        f.write(f"{v:5d}  {r}\n")
