"""Replace / annotate the old m22 motor-use numbers in the Desktop plan files with the physics-step re-measurement."""
import shutil

D = r"C:\Users\acer\Desktop\Obj5_Gait_Plan" + "\\"
NEW = ("**Corrected 4 Dec (physics-step re-measurement, `collab/obj5/m22_true_use.py`, m22 W 40, seeds 0-1, sprint vx > 6.3, "
       "measured leg curve + mirrored braking, request >= 95 % of the limit):** rear knee at the limit 61 % of the time, but "
       "67 % in swing and only 9 % in the stance push; front thigh 28 % (14 % in the push); front knee 27 % (6 % in the push); "
       "rear thigh 9 % (0-1 % in the push); hip side 0 %. Each wheel is in stance only 18-21 % of the stride. Power: legs "
       "+551 W / -340 W (net +211 W), wheels +292 W, no wheel braking. So the knees limit the SWING, not the push; the legs "
       "put in ~1.6x what they absorb; the rear thighs are nearly unused in the push. The old figures (\"knees 63-75 % of the "
       "push\", \"~620 W absorbed vs ~380 W\") were wrong (linear law at 90 %, 50 Hz, torque and speed 19.5 ms apart).")

BLOCK = "\n> " + NEW + "\n"
edits = {
    "step0_overview.md": [37],
    "step1_retraction_test.md": [62],
    "step2_impulse_torque_audit.md": [29, 52],
    "step4_hound_terms.md": [219, 338, 401],
}
for f, lines in edits.items():
    p = D + f
    shutil.copy(p, p + ".bak_before_fix")
    L = open(p, encoding="utf-8").read().split("\n")
    # find end of each paragraph containing the line, insert block after it (from the bottom up)
    for n in sorted(lines, reverse=True):
        i = n - 1
        while i + 1 < len(L) and L[i + 1].strip() != "" and not L[i + 1].startswith(("#", "|", "- ", "* ")):
            i += 1
        L.insert(i + 1, BLOCK)
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(L))
    print("updated", f, len(lines))

pf = D + "PIPELINE_FACTS.md"
s = open(pf, encoding="utf-8").read()
s = s.replace("## Evaluator and runners", "- m22 motor use, re-measured 4 Dec: " + NEW + "\n\n## Evaluator and runners", 1)
open(pf, "w", encoding="utf-8", newline="\n").write(s)
print("updated PIPELINE_FACTS.md")
