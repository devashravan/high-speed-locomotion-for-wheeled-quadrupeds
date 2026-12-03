p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj3_stance_cot_plan.md"
s = open(p, encoding="utf-8").read()
s += """
## Outcome (autopilot, 3 Dec ~16:05): stance change rejected; objective-3 checkpoint = m20b @5033 unchanged
- Grid (`grid3_report.txt`) and fresh-seed confirm (`confirm3_report.txt`, `confirm3b_report.txt`, 12 seeds, parent
  m18v): rear wheels +40 / +60 mm at zero command (front shift dropped: it hurt with a front payload) cut standing
  energy 35 / 40 % (payload, slope, go-stop also lower, slope sliding much smaller), no falls. A wheel-speed gate
  fixed the braking nose dip. It still cost the launch: the dash starts from standing, and the 100 m time grew
  +0.017 / +0.025 s at 0 ms.
- Codex 231 (choice question): reject the bolt-on rule under the no-speed-loss rule unless a trained student shows no
  launch cost.
- Student m21 (m20b recipe + the 40 mm stance in the teacher) vs m20b, paired: standing energy only -16 %, other
  standing cells -1 to -3 %; dash +0.054 s at 0 ms (t 7, 36 seeds) and +0.015 s at 20 ms; slopes -0.03 m/s.
  **Rejected.**
- What objective 3 established: "hip side joint at 0" is already met in straight running (means within 1-3 deg); a
  hip-centring rule makes it worse (the hips sag outward under load) and costs energy; the hip holding torque is set
  by the leg's built-in 144 mm lateral offset, not by the hip angle. The only stance lever that saves energy is
  standing-only (rear wheels forward), and it costs launch speed. No checkpoint change.
"""
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
