"""Insert the team lead's verified m22 motor-use correction (4 Dec) at the top of the step files that still quote the old
numbers, and mark it verified in the overview. Usage: python add_true_use_note.py"""
P = r"C:\Users\acer\Desktop\Obj5_Gait_Plan"
NOTE = ("> **Correction (4 Dec, verified by the team lead; source `collab/obj5/m22_true_use.py`, physics-step re-measurement "
        "of m22 at W 40, sprint vx > 6.3, measured leg curve + mirrored braking, request >= 95 % of the limit):** rear knee at "
        "its limit 67 % of SWING but only 9 % of the stance push; front thigh 14 %, front knee 6 %, rear thigh 0-1 % in the "
        "push; each wheel in stance only 18-21 % of the stride; legs +551 W / -340 W (net +211 W), wheels +292 W, no wheel "
        "braking. Wherever this file still quotes 'knees at their limit 63-75 % of the push' or '~620 W absorbed vs ~380 W', "
        "those old figures are WRONG; read them as the numbers above. Consequence: the knees limit the swing, not the push; "
        "the rear thighs have push headroom; the legs are net positive.\n\n")
for f in ("step1_retraction_test.md", "step2_impulse_torque_audit.md", "step4_hound_terms.md"):
    p = P + "\\" + f
    s = open(p, encoding="utf-8").read()
    if "verified by the team lead; source `collab/obj5/m22_true_use.py`" in s:
        continue
    lines = s.split("\n", 1)
    s = lines[0] + "\n\n" + NOTE + (lines[1] if len(lines) > 1 else "")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("noted", f)
p = P + r"\step0_overview.md"
s = open(p, encoding="utf-8").read()
old = "> **Corrected 4 Dec (physics-step re-measurement"
if "VERIFIED by the team lead" not in s:
    s = s.replace(old, "> **VERIFIED by the team lead (4 Dec); measured in a separate Opus session.** " + old[2:], 1)
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("overview marked verified")
