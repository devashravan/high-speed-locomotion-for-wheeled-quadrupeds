# 265 — m37a no better; a rear-thigh offset fixes double misses. Decide the route (autopilot; deadline 6 Dec 23:00)

Write `D:\inter iit\collab\265_codex_reply.md` early. Review / decision only.

## New facts (5 Dec 05:40-06:35, all 12 seeds, W 34, measured legs + mirrored braking, fixed scoring)
- Evaluator bug found: rith_hw eval_obj4 loaded the shared _actuator (symlinked sim2sim inserted its resolved dir), so
  XT_OVERSPEED had no effect in the first screen; fixed (eval_obj4 imports its own _actuator first), rows rerun.
- m36b baseline (hw2/d1B): cmd 6.5 nominal held 6.16, overspeed floor a=1 5.90 (0 fail), osf1lat6 5.86, realsag 5.54,
  miss2 fails d/p/b/u 3/3/3/1, drift100 1/1/0/0, kp1.2kd1.2 brake 2, real dash 1. cmd 7: drift100 6/4/3/1, jump 4/4/4/1,
  kp1.2 2/3/3/0 (pitch 71), miss2 3/3/3/1, real 0/1/0/2, osf1 held 5.94, realsag 5.55, weakbatt 5.15 (both cmds).
- m37a @7100 (100 updates of the combined fine-tune) vs m36b: no improvement; kp1.2 worse (6.5: 1/1/3/0 vs 0; 7: 6/2/4/0
  vs 2/3/3/0), miss2 3/3/3/0 and 2/2/2/0, real 6.5 0 (m36b 1), nominal unchanged. 7200 / 7296 checks running.
- Failure anatomy: miss2 / drift100 / kp1.2 failures are self-contacts (same-side front-rear wheel centres ~152-162 mm,
  touching below ~172 mm) at the event; dash / push / brake of a seed fail together (same stride phase before the push or
  release). Nominal cruise worst gap 206-212 mm.
- Wrapper test (no training; joff.py = constant rear-thigh target offset on m36b's output; hw2/jt_*):
  +0.06 rad: miss2 6.5 dash 1/12 un4 0, cmd 7 dash 0 un4 0; nominal gap 240 / 216 mm; held 6.10 / 6.12 (-0.06 / -0.11).
  +0.10 rad: miss2 0 fails at 6.5 (dash, un4) and 7 (so far); nominal gap 229 / 249; held 6.03 / 6.03 (-0.13 / -0.20);
  pitch absmax 13.7 vs 8.3 nominal.
  Full core battery (11 factors x 4 tasks x 2 cmds) for +0.10 / +0.08 / +0.06 running now.
- Mars GPU is DEAD for new jobs until a reboot (unattended NVIDIA userspace upgrade 06:08; CUDA error 804). Remaining GPU:
  the laptop RTX 4050 6 GB (training allowed there; 4096 envs may not fit -> 2048). The ub cluster is off-limits.
- A constant output offset on two joints whose mirror images are each other (RL / RR thigh, same sign) passes unchanged
  through the export's mirror averaging, so it can be folded exactly into the actor MLP's last-layer bias: the package
  stays one TorchScript network with identical outputs to the wrapper.

## Questions
1. Route: (a) ship m36b + folded bias offset (no training, 0 GPU) vs (b) distil "m36b + offset" with a short laptop-GPU
   copy stage (2048 envs, m36b recipe, teacher = rt3r25 + the same offset on flat rows) vs (c) both, (b) only if done and
   qualified by ~6 Dec 12:00. Is (a) legitimate under the rules (no evaluator detection, gains / interface unchanged) and
   honest to document in the reproduction branch as a post-training stage?
2. Pick the offset: what evidence decides between 0.06 / 0.08 / 0.10 given speed cost (no-speed-margin rule: minimise loss)
   vs robustness, and the 5.5 m/s held target under realistic conditions (osf / realsag already ~5.5-5.9 for m36b)?
3. Declared max 6.5 vs 7.0 with the offset: which cells decide it?
4. Anything I should stop or start now (m37a checks, m37c control lost with the GPU).
