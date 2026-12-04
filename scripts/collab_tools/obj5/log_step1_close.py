txt = """
- 4 Dec ~03:20 adv90 full check (team lead: "Yes, check adv90"), seeds 0-2 paired with g1: W 33 / 35 at 20 ms braking -17 %
  / -18 % (below the 20 % bar), peak +0.018 / +0.023 m/s, 100 m +0.010 / +0.025 s; at 0 ms peak +0.025 / +0.026, 100 m
  -0.050 / -0.061 s but NEW self-contacts 2/6 (W33 s2, W35 s0); pushes W33 20 ms: braking -22 %, peak +0.017, 100 m
  -0.017 s, no failures. Motor rules (team lead 4 Dec: every joint >= 95 % of limit < 35 % of the time; wheel speed above
  35 rad/s minimal): g1, adv90 AND m26 fail at W 33/34/35 (worst thigh ~39-42 % at 20 ms, worst knee ~36 % and worst wheel
  torque ~41-45 % at 0 ms, over the whole dash; wheels above 35 rad/s 10-28 % of the time). STEP 1 CLOSED: adv90 fails
  (new self-contacts, no speed gain beyond noise, braking bar missed at W 33/35). Next: motor-rule compliance of the
  teacher (governor), asked the team lead whether the 35 % is over the whole dash or the sprint window.
"""
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
p = r"C:\Users\acer\Desktop\Obj5_Gait_Plan\step1_retraction_test.md"
s = open(p, encoding="utf-8").read()
add = """

## 10. adv90 full check and final decision (4 Dec) — STEP 1 CLOSED

Seeds 0-2, paired with g1 (`rt_report_w.py`, `rt_gates.py`, `rt_rules.py`):

| cell | rear braking first 20 ms | peak vs g1 | 100 m vs g1 | failures |
|---|---|---|---|---|
| W 34, 20 ms | -22 % | +0.025 | -0.030 s | none |
| W 33, 20 ms (Codex speed bar: +0.10 m/s or -0.20 s) | -17 % | +0.018 | +0.010 s | none |
| W 35, 20 ms | -18 % | +0.023 | +0.025 s | none |
| W 34, 0 ms | (at floor) | +0.028 | -0.016 s | none |
| W 33, 0 ms | (at floor) | +0.025 | -0.050 s | **self-contact 1/3** (s2) |
| W 35, 0 ms | (at floor) | +0.026 | -0.061 s | **self-contact 1/3** (s0) |
| W 33, 20 ms, 250 N pushes | -22 % | +0.017 | -0.017 s | none |

**Motor rules (team lead, 4 Dec): every joint >= 95 % of its limit for < 35 % of the time; wheel speed above 35 rad/s as
low as possible.** Over the whole dash, g1, adv90 and m26 all FAIL at W 33/34/35: worst thigh ~39-42 % at 20 ms, worst
knee ~36 % and worst wheel torque ~41-45 % at 0 ms; any wheel above 35 rad/s 10-28 % of the time (adv90 +4-6 points at
20 ms vs g1). Codex 241 wheel-release bursts are now report-only.

**Decision:** adv90 fails (new self-contacts at 0 ms, braking bar missed at W 33 / 35, no speed gain beyond seed noise
at W 33 / 20 ms). Step 1 is closed without a teacher change. What it leaves: (1) a measured 20 ms deficit (rear wheels
land ~1.1 m/s forward and brake about as much as they push), (2) the logger and touchdown tools, (3) the finding that
the current line (g1 / m26) breaks the 35 % motor rule, which now comes before any speed work.
"""
if "## 10. adv90 full check" not in s:
    open(p, "w", encoding="utf-8", newline="\n").write(s + add)
print("ok")
