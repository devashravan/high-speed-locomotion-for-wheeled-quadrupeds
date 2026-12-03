"""Plans (3 Dec): the team has NO hardware. Rewrite the hardware-dependent parts of the objective 3 and 4 plans."""
import os
P = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\plans"

f4 = os.path.join(P, "obj4_sim2real_plan.md")
s = open(f4, encoding="utf-8").read()
reps = [
    ("(Time-in-State: real car 20 / 17 / 13 vs 11 / 7 laps of 24 at 20 / 60 / 100 ms). Decided on hardware timing data |",
     "(Time-in-State: real car 20 / 17 / 13 vs 11 / 7 laps of 24 at 20 / 60 / 100 ms). **Not implementable** without a "
     "measured delay at inference (no hardware); we take its lesson instead: train on varying delay, not only fixed |"),
    ("| Hwangbo et al., Science Robotics 2019 (actuator network) | only if hardware logs show the measured motor law misses the real dynamic response |",
     "| Hwangbo et al., Science Robotics 2019 (actuator network) | **not possible** (needs logged hardware trajectories); our "
     "stand-in is the organiser's measured (dyno) leg curve with mirrored braking, already in the evaluator, plus the "
     "torque-scale sweep in step 2 |"),
    ("jitter and observation delay stay test-only unless an isolated failure falls inside measured hardware timing.",
     "jitter and observation delay stay test-only unless an isolated failure appears inside the 0-20 ms band the team "
     "lead specified (item 7); 0-20 ms is our stand-in for the unknown real timing."),
    ("   Sandha Time-in-State decision documented with hardware timing data, Hwangbo held for hardware.",
     "   Sandha and Hwangbo recorded as not implementable without hardware, with the stand-ins used."),
]
for a, b in reps:
    assert s.count(a) == 1, a[:60]
    s = s.replace(a, b)
i = s.index("## Needs hardware (ask the team now)")
s = s[:i] + ("## No hardware (team lead, 3 Dec: \"this is not possible we dont have the hardware\")\n"
             "Everything closes in simulation. Unknown real timing and actuator response are covered by ranges, not by\n"
             "measurement: delay 0-20 ms fixed and jittered (item 7's own band, plus 30 ms as stress), leg torque x 0.8-1.1,\n"
             "kp / kd x 0.8 / 1.2 in the evaluator only, the organiser's measured leg curve. Claims are worded as \"robust\n"
             "in simulation across these ranges\", never as hardware results.\n")
open(f4, "w", encoding="utf-8", newline="\n").write(s)

f3 = os.path.join(P, "obj3_stance_cot_plan.md")
s = open(f3, encoding="utf-8").read()
s += ("\n## No hardware (team lead, 3 Dec) — what changes above\n"
      "There is no robot to measure battery power on, so items 1, 2 and 7 of the literature additions cannot run.\n"
      "Replacement:\n"
      "- The final ranking stays in simulation. Because Nai et al. showed the mechanical + I^2 R proxy can rank\n"
      "  policies wrongly, a stance change is accepted only if it wins on **every** proxy variant we can compute:\n"
      "  mechanical CoT, sum of tau^2 (all actuators), and the electrical proxy over the motor-constant / regen sweep;\n"
      "  plus the physical quantities that do not depend on motor constants (holding torque per joint, wheel-to-hip\n"
      "  offsets). A change that wins on one and loses on another is reported, not adopted.\n"
      "- Claims are worded as simulated joint-torque / energy-proxy reductions, never as battery CoT.\n"
      "- The data-logging request to the team is dropped.\n")
open(f3, "w", encoding="utf-8", newline="\n").write(s)
print("patched")
