# Plan m15L (Claude): train a faster launch with blocks / uneven / payload / pushes / delays in the loop (1 Dec)

Team lead, 1 Dec: "Train launch on obstacles but maintain all stability etc"; scope "uneven , flat , upto 10cm blocks ,
pushes , delays , 10kg payloads etc"; fix the contact terminations. Bars / step are NOT xTerra - not a goal, not a gate.
Base m14 @3289. GPT's first plan: `200_codex_reply.md` (written before the scope correction: it still has bars / step).

## What the code does today (m14's task, read from the 1 Dec Mars source + a probe of the built task)
- Training terrain: flat 36 %, random rough 31 %, blocks ("HfDiscreteObstacles", 2-10 cm by curriculum row) 29 %,
  uneven strip 4 %. No bars, no step, no slope.
- Standing starts at a sprint command with blocks ahead: ~4 % of resets (blocks / rough dash rows, 5.5-6.5 m/s).
- Copy term (weight 1000) on EVERY row, labels = m14's teacher: PPO cannot move the launch at all now.
- Terminations on every tile: trunk-terrain, 70 deg tilt, leg-leg / wheel-wheel contact (the flat-only bug was fixed on
  27 Nov; m14 had it on all tiles). NOT a termination anywhere: leg / wheel against the TRUNK (only a -4 penalty), but
  the judge fails a run on it. m14's judged self-collisions on blocks / mixed were all same-side wheel-wheel (already
  terminated); calves scrape blocks in every 10 cm run (judge: warning only).

## The run (one job, ~1 h on Mars, needs the team lead's go)
1. **Launch cohort L** (new reset flag, ~20 % of envs): standing start, 0-1 s stand, then the top command (7.0 = the
   package max, line hold as the judge). Terrain: 40 % flat, 35 % blocks tiles (rows spread evenly over 2-10 cm),
   25 % rough / uneven. 10 kg payload on 30 % of L (half centred, half off-centre up to 7 cm). Action delay 0 / 10 / 20 ms
   (0.3 / 0.35 / 0.35). Pushes only after the launch window (from 4 s on, as the existing push event).
2. **Copy term off only in the launch window** of L rows (command onset to 3.0 s); everywhere else, including every
   non-L row and L rows after 3 s, labels = m14 at weight 1000 as in m14's run. So turning, sideways, braking,
   push recovery, payload cruise and the vector tracking stay m14's.
3. **Reward in the window**: forward progress along the line from command onset (capped per step so a spike earns
   nothing), plus the existing guards made active in the window: launch dip / pitch (<= 4 deg dip, no nose-up),
   same-side wheel gap (>= m14 per phase), track width / hip spread (friction rule), knee and wheel speed
   (<= 40-41 rad/s), torque <= 95 % of the DC limit, calf-vs-terrain contact cost. A clean finish of the window with
   no contact pays a small bonus, so rushing into a block and scraping does not pay.
4. **Terminations = the judge's**: add leg / wheel vs trunk contact to the contact termination on every tile (one
   shared -100 failure charge); keep the rest. Calf vs terrain stays a cost.
5. 10 critic-only updates, then up to 120 actor updates, LR 1e-5, saves every 10. Development check every 30 updates
   on Mars (12 seeds): flat dash 0 / 10 / 20 ms, blocks 10 cm, uneven 4 / 8 cm, payload dash, the push cases.
   Stop on a new fall / contact, a wheel-gap or dip breach, or no flat gain by +60.

## Gate (final, Mars, paired seeds against m14)
- Flat 100 m: mean over 0 / 10 / 20 ms <= 17.15 s (m14 17.23), no delay slower than m14 + 0.05 s, peak >= 6.0 at each
  delay, 0 falls / self-contacts at 0-20 ms.
- Blocks 10 cm + uneven 4 / 8 cm + dash on uneven: passes >= m14 on 12 noise seeds, no new falls.
- Payload 10 kg (centred, +-7 cm off-centre, corner): passes >= m14, no new falls.
- Pushes (stand / half / max / turning / braking): >= m14, no new falls.
- Posture / motor: wheel gap >= 288.1 mm at 0 ms, dip <= 4 deg, no nose-up, no leg spread at friction 0.2-1.0,
  wheel speed and torque no worse than m14, action std < 0.3, vector table kept.
- Bars / step reported only.

## Expected
0.1-0.2 s on the 0 / 10 / 20 ms mean (GPT: 0.08-0.15 s). A run with no gain is possible; m14 stays if the gate fails.

## GPT round 201 (`201_codex_reply.md`) - agrees on the shape; changes I take
- Launch terrain 40 % flat / 35 % blocks 2-10 cm (rows balanced) / 15 % random rough / 10 % uneven strip; uneven starts
  moved toward the first feature; spawns varied so first contact comes close and at ~4 m.
- Payload offsets fore / aft AND sideways up to 7 cm; payload and delay balanced across terrain.
- Reward: no clean-window bonus (it can pay for waiting); on blocks / uneven pay progress from feature entry through
  clearance, with a shortfall cost against clean-m14 floors; the launch clock keeps running if the robot slows.
- Torque 95 % as a soft cost (m14 already exceeds it in bursts).
- Trunk-terrain latched with no force floor; first physics step included; one -100 failure charge.
- Before actor updates: check on Mars that clean-fast > clean-cautious > stalled > contact in total discounted reward.
- Gate adds: >= 0.08 s faster than m14; per-case match on 12 paired seeds, zero new falls / self-contacts per event.
- Open point: m14's own launch dip at 0 ms is 3.8 deg mean, 4.5 deg worst seed. A 4 deg per-seed limit is stricter than
  the parent. Team lead to choose: "<= 4 deg mean and no worse than m14 per seed" or "<= 4 deg every seed".

## Code + GPT 202 review (1 Dec ~14:10)
Code: `tools/patch_objl1.py`, `patch_objl1_alg.txt`, `payload_l1.sh`, `d5_go_l1.sh`, `mars_l1.sh`, `mars_l1check.sh`.
Smoke 1 found the start point / heading read before the simulator updated (window distance -8 m): fixed (read at the
first step). Smoke 2: window distance flat 7.85 m / rough 7.37 m (frozen m14), release share 3.4 %, cohort 20 % of
resets (28-30 % of env time), loaded 30 %, lags 0/10/20 even; trunk-only contacts 3 per 10 000 steps, all while already
tilted > 30 deg (falling), none in the launch window.
GPT 202 asked to hold the run for: (taken) 0-1 s stand on every L episode, line hold on every L dash, one-shot failure
charge for L episodes on falls / trunk-terrain; (NOT taken, reported) a replay of fast / cautious / stalled / contact
returns, fresh Adam instead of the resumed one (m14's run resumed Adam too), first-policy-step contacts and the 1 N
trunk-terrain force floor (inherited from m14's task), pushes kept off the launch window (pushed rows inside the window
are held to m14 instead).

## Result of run m15l (1 Dec 14:04, Mars, 10 + 120 updates) - NULL
Student vs m14 on the released launch rows moved 0.0012-0.0019 (legs) / 0.0022-0.0033 (wheels) action units, the same
as on held rows; BC / PPO gradient ratio 6-9.6; KL 0.0004. Dev check (12 seeds, paired): 100 m 17.31-17.33 / 17.04 /
17.36-17.37 at 0 / 10 / 20 ms vs m14 17.32 / 17.02 / 17.36; peaks, gap, dip 3.8, pitch identical; payload 7/7, pushes
21-22/23 like m14; group E 27-34/36 vs 32 (2 seeds: noise, the policies are near-identical). The copy term pinned the
launch (the Arm20g failure again). GPT 203 asked for the smallest change that lets it move.

## GPT 203 fix (release-only PPO + weak hold + fresh Adam) - smoke 4 (1 Dec 14:38, 256 envs, 3 actor updates)
lambda 2: launch rows moved 0.029 / 0.032 (legs / wheels) from m14 - but held rows moved 0.010 / 0.012 (GPT's limit
0.003 / 0.005), KL 0.017, BC/PPO gradient 0.11; window distance flat 9.8-10.0 m (frozen m14 ~8.4-9.6), blocks 6.07 in
the last smoke update (m14 ~8.5; few envs). lambda 2 is too weak; proposed pilot m15l2 = lambda 30, 10 critic + 30
actor updates, saves every 10, GPT's +10 / +20 / +30 stop rules. Needs the team lead's go.

## Pilot m15l2 (1 Dec ~15:30, lambda 30, release-only PPO, fresh Adam, 10 + 30 updates) - STOPPED by the stop rule
Release rows moved 0.006-0.010 (legs) / 0.004-0.007 (wheels) from m14, held rows 0.0033 / 0.002-0.004 (ratio ~2.5-3,
GPT's bar 0.010 and 3x: borderline); BC / PPO gradient 0.4-2.2; KL 0.002. Window distance no trend (flat 8.4-9.3 m,
blocks 8.1-9.0, rough 7.2-8.0). Mars dev check, 12 paired seeds: 100 m 17.30-17.32 / 17.02-17.05 / 17.35-17.37 s vs m14
17.32 / 17.02 / 17.36; dip 3.9-4.0 (m14 3.8); gap 284-290 mm; payload 7/7; pushes 21/23 (= m14). Group E seed 0: 10 / 12 / 8
of 18 for c3310 / c3320 / c3328 vs m14 16 (seed 1: 16-17 vs 16). No flat gain, no distance gain, obstacle seed 0 worse:
the pilot fails its own gate -> not continued. Two reward runs, no launch gain; m14 stays.
