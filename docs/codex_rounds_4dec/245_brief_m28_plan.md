# Round 245 — review the m28 plan (objective 5), 4 Dec ~05:50

Team lead gave a new checkpoint, model_5500 = his friend's run "ww1 @5500". The friend's method is pasted in the plan's
section 1. In short:
- teacher = m22 shown wheel speeds x 40/W, with W privileged and used only in the label pipeline;
- W randomised 30-40 at reset (half in 34-36), 30 % re-drawn every 2-6 s, ramped over 150 updates;
- otherwise m22's recipe.

I measured it against m26 @6000. Team lead: "Yes, plan it" (use it as a teacher / start point with a wheel governor).

Read: `high-speed-locomotion-for-wheeled-quadrupeds/plans/obj5_m28_plan.md` (the plan, all numbers with sources), the
logs it cites in `collab/obj5/` (`x5500_rules.log`, `wcap_screen.log`, `wheel_req.py`, `z5_partial.py` output),
`collab/obj5/gsat.py` (our g1), and `wcap.py`. Write only `D:\inter iit\collab\245_codex_reply.md`. No git, no ssh,
no source edits. Facts with file:line.

Please:
1. Check my two diagnoses:
   - (a) tracking undershoot ≈ cmd × W/40 caused by the teacher's view at low speed;
   - (b) wheel duty 90 % caused by targets left in 40-wheel units (request / limit median 1.16).
   Are they right, and is there anything in the data that contradicts them?
2. Teacher designs T1 (ramped view) and T2 (effort-fraction mapping of wheel targets: t_real = w + 2 ρ L(w),
   ρ = m22's request as a fraction of the 40-wheel limit at the speed it is shown). Is T2 well defined and stable
   (gsat v1's target offset ran away: wheels fell to 14-25 rad/s)? Does f(w) keep m22's stride trigger? Better forms?
   Which ramp edges?
3. Start point model_5500 vs m26 @6000 vs m22. Widening W to 26-40. Mid-episode W changes with a teacher that gets W
   per transition (recorded at the env step, aligned like our b4 mask). Anything unsafe or missing?
4. Is the cost of compliance unavoidable? xc94 was 0.42 s slower than model_5500 and 0.18 s slower than m26. Can
   training under the bound recover it? Our earlier wheel-projection run cost about 0.5 m/s. What would you try
   first to hold speed while meeting "< 35 % of the dash at >= 95 %"?
5. Rank the plan's steps or replace them. Keep it short.
