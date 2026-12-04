"""Trim the longest MEMORY.md index lines (details live in the topic files), fix the night entry's date, add m35."""
p = r"C:\Users\acer\.claude\projects\D--inter-iit-high-speed-locomotion-for-wheeled-quadrupeds\memory\MEMORY.md"
s = open(p, encoding="utf-8").read()
R = {
    "(p4-track-run1-result.md) — ": "relearned gait from ~1100, 4.3 m/s at 2200; my stop call was wrong; Track2 5500 fastest, 6998 passes 46/46 at 4.0",
    "(measured-law-sweep-findings.md) — ": "24 Nov: Stab2-250 82/114 on judge's curve; early MeasFast labels better; H = payload x rough + latency x rough",
    "(flipped-law-stability-30nov.md) — ": "obstacles fail by launching into them; calm-when-slow wrapper 22/54 -> 31/36 at 6.19; eval default = measured + flipped",
    "(calm-gait-speed-levers-30nov.md) — ": "m5 @2420 6.374 / 17.70 s via rear-thigh lead; pair seeds, fresh seeds; t10 / t15 stride teachers; plans/speed_calm_gait_plan.md",
    "(motor-limits-knee-wheel-30nov.md) — ": "30 Nov: knee <= 40 %, peak 6.3-6.4; gov9; teacher b25f35 for m6; laptop max 2 evaluators",
    "(discord-30nov-std-peak-torque.md) — ": "action std < 0.3 (ours 0.237); peak torque not holdable (front thigh 21 %); paper-style report",
    "(xterra-feedback-30nov.md) — ": "their test: flat + 15/25 deg, vx -1..7 sweep, 2 pushes, 10 kg off-centre; s3d's lost points listed",
    "(xterra-list-teacher-t2.md) — ": "their peak within ~5 s; T2 = s3d launch + m5 sprint + boost + stride + yaw-gated hip rule",
    "(blocks-payload-analysis.md) — ": "1 Dec: all models fall on 10 cm blocks with 10 kg; COM forward / corner never clean; pb_blocks.py",
}
out = []
for ln in s.split("\n"):
    for key, new in R.items():
        if key in ln:
            ln = ln.split(key)[0] + key + new
    if "(night-4dec-results.md)" in ln:
        ln = ("- [Night 3->4 Dec results](night-4dec-results.md) — m30 fast but fails gap + motor rules; m34 @6399 meets both"
              " motor rules, gap near m26, 0.3-0.4 s slower")
    out.append(ln)
s = "\n".join(out).rstrip("\n") + "\n"
if "m35-shake-rule-4dec.md" not in s:
    s += ("- [Shake rule + m35 (4 Dec)](m35-shake-rule-4dec.md) — proportional speed-aware shake drop in teacher rt3q10: "
          "blocks10 fails 2/36 vs 9/36, faster on rough; m35 smoked, awaiting go\n")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print(len(s.encode("utf-8")), "bytes")
