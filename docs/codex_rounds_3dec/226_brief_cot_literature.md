# 226 — Independent literature search: cost-of-transport optimisation (objective 3)

Write `226_codex_lit.md`. Search the literature yourself (web search allowed and expected), independently of Claude,
who is doing the same search in parallel. No code edits, no launches, no git, no ssh.

## Context (short; full plan in `collab/225_obj3_plan_merged.md`, measurements in `collab/224_claude_plan.md` section 0)
- Robot: wheeled-legged quadruped (DHAV-Hy), 4 legs x (hip side, thigh, calf) + a driven wheel at each foot, ~23 kg,
  blind RL policy at 50 Hz, PD targets (kp / kd fixed by hardware rules), DC-motor torque-speed limits. Speeds 0-7 m/s:
  it rolls on wheels up to ~4 m/s and switches to a striding (trot-like, flight phases) gait above that.
- CoT will be judged on hardware from battery power. Our measurements: up to ~3 m/s mechanical work is 92-98 % wheel,
  and 99-100 % of the leg motors' copper loss is static holding torque (hips 21-27 % of it); at 5-7 m/s the thighs'
  motion dominates (~75 % of the copper proxy). Simulator CoT = sum |tau dq| / (m g v), which cannot see holding loss.
- Our method: rule teachers on a trained parent policy (stance operators: hip centring, fore-aft wheel shift via leg
  IK, speed-gated so the sprint is untouched) found by screening / response surfaces, then distilled into a student.
  The team lead's rule: no speed may be traded for CoT (drop as little as possible, gains welcome).

## What I want
1. Search for work on cost-of-transport / energy optimisation for legged and especially **wheeled-legged** robots
   (e.g. ANYmal on wheels, Swiss-Mile, Ascento, Unitree B2W / Go2-W, Tencent Ollie, wheel-legged RL), including:
   electrical energy models for quadruped actuators (copper loss, regeneration, joule heating penalties in RL),
   posture / stance / leg-configuration effects on holding torque and battery draw, gait selection by energy
   (walking vs rolling vs hybrid), and RL energy rewards that did not cost speed.
2. Shortlist the **2 most relevant papers for our problem** (not the most famous). For each: full citation, a link you
   verified, what they did, the numbers they report, and exactly what we could take into our plan (a measure, an
   operator, a reward term, a gate, a pitfall). Then list up to 6 runners-up in one line each.
3. Mark anything you could not verify. Keep it under ~1.5 pages.
