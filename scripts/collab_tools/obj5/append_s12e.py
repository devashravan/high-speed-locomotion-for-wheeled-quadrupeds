txt = r"""

### 12e. Stage-2 runs during the night (m31 -> m34). Each one was stopped at its +100 gate, or kept.

| run | change | +100 result (12 seeds) | decision |
|---|---|---|---|
| m31 | from m26, teacher rt03, gap floors | dash gap min 237 / 233 mm; laptop wheel 31-37 %, fails at W33 | stopped |
| m32 | + held rows carry the same corrections (`patch_m32`) | W34 gap 284-298 on all seeds; W33 one seed 236; wheel 32-39 % | stopped at 6134 |
| m33 | + one-sided wheel hinge (W-relative, 0.88) | wheel 17-18 %, but the W28 dash collapsed (36.5 s); dips 237-242 | rejected |
| m34 | resume m32 @6100; teacher rt3x; hinge only for W >= 31 (0.90); front-knee cost | see below | kept |

What each run showed:

- **m31: the student blends the teacher with the parent.** The trainer's own s3c comment says it: "the actor does not
  observe flat, unloaded". The student settles at a mix of rt03 and the m26 hold targets, so the teacher's small
  corrections get diluted.
- **m32: the held-row corrections fix most of that blend.** The rare dips that remain have one mechanism, found with
  `dip_actions.py` and `front_ext_scan.py` over 188 logs. A FRONT knee extends past its no-load speed and flies open to
  its straight stop while the thigh is swung back. On the student's own observations the teacher commands the same thing,
  so this is a state problem, not a label problem.
- **m33: a wheel bound tied to each run's W starves the low-W stride.** At W 28 it acts from 22 rad/s.
- **rt3x** = rt03 + front-knee early-flexion trim 0.08 (Codex 253 formula, `kfront.py`) + rear-knee trim 0.12. All
  motors pass at W 33-35; gap 293-301 mm. On the m32 dip seed, the same trim takes the gap from 236 to 291 mm.

**m34 @6200** (resume m32 @6100, 100 updates):
- Motor rules, laptop, 0 ms, W 33-35, every motor passes:
  - knee 33.3-34.3 %;
  - wheel 20.2-26.5 %, now at the teacher's level.
- Mars, 12 seeds:
  - 0 self-contacts in 180 runs;
  - dash gap min 289.0 / 280.8 mm at W 34 / 33 (m26 291.2 / 285.3); no deep dips;
  - push gap min 227.5 / 218.8 mm (m26 223.1 / 227.8);
  - 100 m 17.90 / 18.15 s (m26 17.52 / 17.80);
  - W28 dash 20.6 s, so the stride is kept.

The final m34 checkpoints and the full battery come in 12f.
"""
p = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans\obj5_deep_analysis.md"
open(p, "a", encoding="utf-8").write(txt)
print("ok")
