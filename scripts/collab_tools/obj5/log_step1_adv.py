txt = """
- 4 Dec ~03:05 step 1 follow-up after Codex 242 (it showed the rear-thigh retraction request is NOT saturated 40-20 ms
  before contact: >= 95 % on 0-0.3 % of substeps; my '+1 rad' read used issued, not delayed, targets). Tested on the
  laptop, W 34, seeds 0-2 paired with g1:
  pred.py (my delay compensation, newest leg positions + v x DT): pd10 / pd20 at 20 ms +-0.03 m/s, contact speed
  unchanged or worse; at 0 ms -0.05 / -0.16 m/s -> no.
  adv.py (Codex 242 #1: one tick before the natural reversal, rear-thigh retraction torque at K x measured-curve bound,
  aimed at q + 0.02 qdot, target change <= DQ): adv90 (K 0.9, cue phi+0.02 phidot crossing -0.35, DQ 0.15): 20 ms
  braking -22 %, contact-point speed +0.81..+0.91 (g1 +1.11..+1.22), retraction -1.0..-1.3 rad/s (g1 -0.3..-0.5),
  peak +0.025 m/s, 100 m -0.03 s; 0 ms peak +0.028, -0.016 s; all clean, gap unchanged. advq30 (DQ 0.30): 20 ms -27 %
  braking, -0.077 s, but 0 ms self-contact 3/3. adve45 (earlier cue -0.45): 0 ms self-contact 3/3, +1.8 s. -> adv90 is
  the only safe variant; mechanism moves (passes the >= 20 % braking bar at W 34) but speed gain is within noise; Codex 239
  speed bar (+0.10 m/s or -0.20 s at W 33 / 20 ms) not yet tested. Torque and wheel-release gates not yet computed.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
p = r"C:\Users\acer\Desktop\Obj5_Gait_Plan\step1_retraction_test.md"
s = open(p, encoding="utf-8").read()
add = """

## 9. Follow-up after Codex round 242 (4 Dec) — step 1 REOPENED with a new probe

Codex 242 corrected section 8's reading: in g1's 20 ms traces the positive rear-thigh request is >= 95 % of its signed
limit on only 0-0.3 % of substeps 40-20 ms before contact (the "+1 rad" came from issued, not delayed, targets), so an
earlier reversal is still possible. Tested at W 34, seeds 0-2, paired with g1:

| probe | what | 20 ms: braking first 20 ms | 20 ms: contact speed at touchdown | 20 ms: peak / 100 m vs g1 | 0 ms: peak / 100 m vs g1 | failures |
|---|---|---|---|---|---|---|
| pd10 / pd20 (`pred.py`) | newest leg positions extrapolated by velocity x 10 / 20 ms | -9 % / -5 % | unchanged / worse | -0.01 / +0.03 m/s | -0.05 / -0.16 m/s | none |
| **adv90** (`adv.py`, Codex 242 #1) | one tick before the natural reversal: rear-thigh retraction torque 0.9 x bound, aimed at q + 0.02 qdot, target change <= 0.15 rad | **-22 %** | **+0.81..+0.91 m/s** (g1 +1.11..+1.22) | +0.025 m/s / -0.03 s | +0.028 m/s / -0.02 s | none, gap unchanged |
| advq30 | same, target change <= 0.30 rad | -27 % | +0.62..+0.65 | +0.026 / -0.08 s | **self-contact 3/3** | yes |
| adve45 | earlier cue (-0.45) | -8 % | +0.77..+0.82 | +0.030 / -0.09 s | **self-contact 3/3**, +1.8 s | yes |

adv90 is the only safe variant. It moves the touchdown mechanism (passes the >= 20 % braking bar at W 34; executed
retraction -1.0..-1.3 rad/s vs g1 -0.3..-0.5), but its speed gain is within seed noise. Not yet done: W 33 / 35, the
Codex 239 speed bar (+0.10 m/s or -0.20 s at W 33 / 20 ms), the signed-torque and wheel-release gates, pushes.
"""
if "## 9. Follow-up after Codex round 242" not in s:
    open(p, "w", encoding="utf-8", newline="\n").write(s + add)
print("ok")
