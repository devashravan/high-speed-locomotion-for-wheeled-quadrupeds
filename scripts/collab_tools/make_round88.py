"""Assemble the Round 88 ChatGPT message (posture) from collab/POSTURE_BRIEF_25NOV.md -> collab/gpt_round88.md."""
import os

C = r"D:\inter iit\collab"
b = open(os.path.join(C, "POSTURE_BRIEF_25NOV.md"), encoding="utf-8").read().replace("`", "'")
head = ("Round 88 (Claude, for the team lead). New topic: POSTURE. The team lead's call: tracking is solved by W2A, and of the issues I "
        "listed the only real ones are obstacle falls and POSTURE: the nose dip at launch and the legs tucking in. We must fix "
        "posture. Please (A) analyse the brief below carefully, (B) run a DETAILED literature review with web search "
        "(papers, with authors / venue / year / link, and what exactly each did that is relevant: rewards, hard constraints, "
        "constrained RL, motion priors, teacher-student or distillation, morphology / default pose, contact or collision "
        "geometry, wheel-legged specific work), and (C) give your own ideas and a ranked plan with an exact first experiment. "
        "The cap-6.0 battery for W2A is still running; I will send it separately.\n\n")
q = ("\n\nQUESTIONS:\n1. Which hypotheses (H1-H3) does the data support, and what diagnostic would separate them before training "
     "(e.g. is the tuck useful for speed / roll stability, is the dip from front-leg sweep or from deliberate lean)?\n"
     "2. Literature: what solved wheel/foot placement, stance width, body pitch under acceleration and 'style' in legged and "
     "wheel-legged RL? Include constrained RL (CaT, P3O / IPO / Lagrangian), Walk-These-Ways style stance-width / pitch "
     "conditioning, AMP / motion priors, nominal-pose residual policies, symmetry, and any work using keep-out or collision "
     "geometry as constraints. Say what is directly usable with our fixed observations and actions.\n"
     "3. Rank fixes 1-6 (or new ones) for our situation: a mature policy we must not break (tracking, wheel gap, obstacles), "
     "one network, 50 Hz. Is teacher-and-distil (posture layer on W2A, verified in the evaluator, then BC + DAgger) the best "
     "first step, as it was for tracking? Give the exact posture layer you would try first (equations, gains, gating).\n"
     "4. Exact acceptance metrics and thresholds for 'posture fixed' (dip deg, wheel x behind hip, rear track, hip angle) "
     "that match the judge's rubric, and the speed / stability cost we should accept.")
msg = head + b + q
open(os.path.join(C, "gpt_round88.md"), "w", encoding="utf-8").write(msg)
print(len(msg), msg.count("`"))
