txt = """
- 4 Dec ~03:00 step 1 pilot DONE (team lead: run it at 20 ms). v1 wrapper rtr.py (Codex's +1 rad/s, 20 mm cap) not run:
  its knee load cue was no better than chance (rt_cue_check.py: ~45-70 % wrong) and traces (rt_trace.py) show the rear
  thigh PD request already at its limit in late swing (target - position ~ +1 rad one tick before touchdown), so +0.04 rad
  cannot matter. v2 rtr2.py = start the retraction EARLIER (late forward swing: hip-axle angle > -0.35 and rising),
  rearward hub shift 20 mm (rt2a) / 50 mm (rt2b) at constant hub height; identity 0.0, untouched outputs 0.0.
  W 34, seeds 0-2, paired with g1: 20 ms: braking -5 % / +1 % (no change), contact-point speed at touchdown unchanged
  (+1.1..+1.3 m/s), peak -0.068 / -0.106 m/s, 100 m +0.10 / +0.30 s -> FAIL; stop rule 'increment fails to change
  executed touchdown motion' met. 0 ms side effect: peak +0.068 / +0.065, 100 m -0.08 / -0.10 s (not the tested mechanism:
  0 ms braking is at the floor). Conclusion: at 20 ms the late rear touchdown is set by the delay with the swing joints
  already saturated; a retraction rule cannot fix it. Step 1 closed; next step 2 (audit).
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
p = r"C:\Users\acer\Desktop\Obj5_Gait_Plan\step1_retraction_test.md"
s = open(p, encoding="utf-8").read()
add = """

## 8. Pilot result and decision (4 Dec, laptop) — STEP 1 CLOSED

**Why the wrapper changed before the pilot.** The planned v1 wrapper (`collab/obj5/rtr.py`, +1 rad/s, 20 mm cap) was
built and passed its identity checks, but was not run: (a) its knee-tracking-error load cue was no better than chance
against true wheel contact (`rt_cue_check.py`: wrong on 44-71 % of contact ticks); (b) traces (`rt_trace.py`) show the
rear wheel lands at the forward peak of the hip-axle angle, and one tick before that the policy already asks for a strong
retraction (thigh target - position ~ +1 rad, i.e. a request at the thigh's torque limit), so a ~0.04 rad addition cannot
move the reversal. v2 (`collab/obj5/rtr2.py`) instead starts the retraction EARLIER: when the rear hip-axle angle is above
-0.35 rad and still rising (late forward swing), shift the rear hub 20 mm (rt2a) or 50 mm (rt2b) rearward at constant hub
height through J(q)^-1 (each joint capped at 0.15 rad). Identity at 0 shift: max diff 0.0; hips, front legs and wheels
untouched (0.0).

**Pilot, W 34, seeds 0-2, paired with g1 (A):**

| arm | delay | peak (paired median vs A) | 100 m (paired median vs A) | rear braking in first 20 ms | contact-point forward speed at touchdown | all finished, no contact |
|---|---|---|---|---|---|---|
| A g1 | 20 ms | 6.03 / 6.07 / 6.08 | 18.21 / 18.20 / 18.25 s | -0.39 / -0.43 / -0.40 N s | +1.11 / +1.22 / +1.11 m/s | yes |
| rt2a (20 mm) | 20 ms | **-0.068 m/s** | **+0.103 s** | -5 % (no change) | +1.09..+1.15 m/s (no change) | yes |
| rt2b (50 mm) | 20 ms | **-0.106 m/s** | **+0.303 s** | +1 % (no change) | +1.13..+1.27 m/s (no change) | yes |
| rt2a | 0 ms | +0.068 m/s | -0.082 s | at the floor (-0.02..-0.04) | ~matched (-0.11..-0.13) | yes |
| rt2b | 0 ms | +0.065 m/s | -0.102 s | at the floor | ~matched | yes |

Same-side wheel gap was not reduced (rt2a/b 276-299 mm vs g1 266-296 mm).

**Decision (Codex 239 D stop rules):** "the increment fails to change executed touchdown motion" holds at 20 ms (contact
speed and braking unchanged), and the 20 ms cell loses speed. **Step 1 is closed; no copy run.** Reading: at 20 ms the
late rear touchdown is set by the delay while the swing joints are already at their limit (consistent with the verified
m22 finding that the knees limit the SWING); a teacher rule that only moves targets cannot make the reversal happen
earlier. The 0 ms speed gain (+0.07 m/s, 3 seeds) is a side effect, not the tested mechanism (0 ms braking is at the
floor), and is not pursued here because the same rule loses speed at 20 ms. Kept for step 2: the 20 ms rear-wheel
braking (each rear stance brakes about as much as it pushes) is a real, measured deficit for the audit and for step 3.
Files: `rt_runs/` (per-run sub.npz, events.csv, events_summary.json), `rt_pilot_report.py`, `rt_pilot_events.txt`.
"""
if "## 8. Pilot result and decision" not in s:
    open(p, "w", encoding="utf-8", newline="\n").write(s + add)
print("ok")
