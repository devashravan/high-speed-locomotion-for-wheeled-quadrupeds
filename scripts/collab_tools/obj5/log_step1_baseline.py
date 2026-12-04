txt = (
    "\n- 4 Dec ~02:35 step 1 started on the laptop (fastest: ~12 s per logged dash, 2 at a time). Built: eval_obj4_sub.py "
    "(patch_duty + patch_sub + hip/trunk fields) in rith-eval-local/scripts; regression: logging off AND on give metrics "
    "identical to eval_obj4.py (92 keys), and g1 W34 seed 0 reproduces zero5 exactly (6.4424 / 17.4596 s); laptop g1 "
    "rebuild == Mars g1 (max diff 0.0). rt_events.py extracts per-wheel touchdowns from sub.npz.\n"
    "  BASELINE (g1, W 34, seeds 0-2, rear touchdowns above 5.5 m/s): 0 ms: braking in the first 20 ms at the noise floor "
    "(median -0.035 N s), contact-point forward speed at touchdown -0.08..-0.12 m/s (already matched), executed retraction "
    "-4.7 rad/s, stance pushes +0.6..+1.0 N s. 20 ms delay: braking -0.39..-0.43 N s per rear touchdown, contact point "
    "moving FORWARD +1.1..+1.2 m/s at touchdown, retraction only -0.3..-0.5 rad/s, stance push only +0.36..+0.39 N s, i.e. "
    "rear wheels net-brake per stance. Codex 239 D stop rule 'baseline braking at noise floor' holds at 0 ms. Asked the team "
    "lead whether to run the pilot at 20 ms only.\n")
open(r"D:\inter iit\collab\AUTOPILOT_LOG.md", "a", encoding="utf-8").write(txt)
p = r"C:\Users\acer\Desktop\Obj5_Gait_Plan\step1_retraction_test.md"
s = open(p, encoding="utf-8").read()
add = ("\n\n## 7. Results so far (4 Dec, laptop)\n\n"
       "**Instrumentation done.** `rith-eval-local/scripts/eval_obj4_sub.py` = eval_obj4.py + patch_duty + patch_sub + hip "
       "(thigh-body) position/velocity and trunk rotation per substep. Regression: with logging off and on, metrics.json is "
       "identical to eval_obj4.py on all 92 keys; g1 W 34 seed 0 dash0 reproduces the zero5 row exactly (6.4424 m/s, "
       "17.4596 s). Laptop rebuild of g1 == Mars package (max diff 0.0). Speed: ~12 s per logged dash, 52 MB sub.npz. "
       "Runner `collab/obj5/rt_run.sh`, events `collab/obj5/rt_events.py` (onset = Fz > 5 N for 2 substeps after >= 20 ms "
       "without contact; contact-point velocity v_axle + w_wheel x r_c).\n\n"
       "**Baseline (arm A = g1, W 34, seeds 0-2, rear touchdowns with trunk vx > 5.5 m/s):**\n\n"
       "| delay | rear touchdowns | braking J in first 20 ms (median) | noise floor | contact-point forward speed at touchdown | executed retraction rate | stance push J+ | stance brake J- |\n"
       "|---|---|---|---|---|---|---|---|\n"
       "| 0 ms | 226-229 per run | -0.035 N s | 0.000 | -0.08..-0.12 m/s (backward, ~matched) | -4.7 rad/s | +0.6..+1.0 N s | -0.035 N s |\n"
       "| 20 ms | 317-343 per run | -0.39..-0.43 N s | 0.000 | +1.1..+1.2 m/s (forward) | -0.3..-0.5 rad/s | +0.36..+0.39 N s | -0.40..-0.42 N s |\n\n"
       "Reading: at 0 ms the rear wheels already land with the contact point nearly matched to the ground and almost no "
       "braking: Codex 239 D's stop condition 'baseline braking at the trace noise floor' holds at 0 ms. At 20 ms the swing "
       "reverses late (retraction rate ~10x lower), the contact point still moves forward ~1.1 m/s at touchdown, and the "
       "rear wheels brake about as much as they push in each stance. Event counts (> 1 rear touchdown per stride) suggest "
       "wheels bounce off and re-touch after >= 20 ms in the air (to be checked). Decision asked from the team lead: run the "
       "pilot targeted at 20 ms (0 ms kept as a must-not-get-worse check) or stop.\n")
if "## 7. Results so far" not in s:
    open(p, "w", encoding="utf-8", newline="\n").write(s + add)
print("ok")
