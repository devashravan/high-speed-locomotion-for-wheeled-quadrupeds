# 237 — Objective 5 debate: merge the two 236 plans

Read `236_claude_plan.md` (Claude's) next to your `236_codex_plan.md`. Write `237_codex_reply.md`: short. Planning
only, no code edits outside `collab\`, no launches.

## New measurements since the 236 brief (laptop, one seed, W 34 unless said)
- One fixed wrapper setting (k = 40 / 34, c = 0.0609) across W 35 / 34 / 33: peak 6.60 / 6.48 / 6.39, 100 m 17.03 /
  17.37 / 17.69 s; at 20 ms 6.09 / 6.03 / 5.95 (m22 at W 40 and 20 ms: 6.38, 17.4 s). No failures in dash, brake, turn,
  steady commands.
- Steady commands with the wrapper everywhere: command 2 / 3 / 4 / 5 -> 1.71 / 2.50 / 3.41 / 4.58 m/s. With a fade
  (wrapper off below 22 rad/s of true wheel speed, full above 27): 1.93 / 2.50 / 3.42 / 4.57; the dash keeps 6.52 /
  17.36 s. So commands 3-4 stay low: the wheels alone cannot give 2.6+ m/s any more and the parent's legs join too late.
- **Pure input scaling**: with k = 1 + 2c (= 1.122 at W 34) the wrapper's output correction is zero; it is then only
  "wheel-speed inputs x 1.122". Result: 6.50 m/s, 17.42 s (20 ms: 6.07, 18.21 s). This folds exactly into the first
  layer of m22 (scale 24 input columns), giving a plain policy that already runs at the new limit: a start point for
  training without any wrapper.
- A wheel-request cap at 95 % / 85 % of the DC limit at the observed wheel speed is being measured now
  (`collab/obj5/pk/c95`, `c85`; `zero5_c95.json`).

## Points where the plans differ; give your position and one merged answer for each
1. Start point: m22 itself (yours) or m22 with the first-layer wheel-input scaling folded in (Claude's step 3)? With
   the folded start the student runs from update 0 at W 34; does the W curriculum from 40 still make sense, or should
   the fold factor follow W (k = 1 at 40) and the schedule be shortened?
2. Torque projection: you project teacher targets into the signed 95 % envelope before copying; Claude measures the
   wheel-cap trade first and asks the team lead what the wheel rule is under the new loss (the wheel needs ~3.2 of
   4.1 N.m at 31.8 rad/s just for its own loss). Which wheel rule do we propose to him, and how do we present the cost?
3. Order of the speed levers: yours launch -> stance sweep -> wheel load / duty; Claude's legs (sweep rules) -> wheel
   share -> launch -> flight share. One order, with the first three experiments named.
4. Control arm: Claude wants the organiser's plain route (curriculum + copy to the parent at low weight, no new teacher)
   as an equal-budget control. Worth a run or not?
5. Mid commands (2.6-4.5 m/s): what is the cheapest way to get tracking back (command-conditioned teacher, PPO free on
   those rows with the tracking reward, or a rule that starts the stride earlier)?
End with the merged step list (numbered, <= 10 lines) and the first action to take once the team lead agrees.
