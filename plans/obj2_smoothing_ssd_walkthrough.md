# Objective 2 (erratic movements): how we solved it with SSD, phase by phase

This is the story of objective 2 told the way we worked through it together: what each phase was for, why we
chose each knob, test and number, what we found, and what we changed because of it. Numbers come from the files in
`collab/obj2/` (named at each phase).

**SSD = Steer, Search, Distil.**
- **Steer:** write a small, readable rule that bends the trained policy's actions in one direction (here: smaller
  jumps in the leg targets).
- **Search:** find the rule's best settings by measurement, not by guessing.
- **Distil:** train a new policy to copy "parent + rule", so the behaviour lives inside the network.

---

## Phase 0. Diagnose: is there anything erratic at all?

**Why this phase:** "erratic movements" is vague. Before fixing anything we had to measure it, otherwise we could
end up "fixing" something that was fine and paying speed for nothing.

**What we did** (`erratic.py`, `erratic_m17a.json`): we ran the parent (m17a at that time) through **13 behaviours**:
- standing; driving forward at 1, 3 and 5 m/s; the 100 m dash at 7 m/s;
- reverse, sideways, yaw in place, a turning drive;
- braking 7 → 0, a command-switching sequence, 6 cm uneven ground, a 15° slope.

For every run and every joint group (hip, thigh, calf, wheel) we measured:
- **how big the action change is from one 20 ms step to the next**: the mean, and the p99 (the size reached only
  1 % of the time);
- **chatter**: how often the action reverses direction with a big change two steps in a row;
- **high-frequency shaking**: the share of joint-velocity power above 10 Hz;
- **torque peaks** (p99 of torque / limit).

**What we found:**
- Up to about 4 m/s the robot is smooth. Action change p99 ≤ 0.29, chatter ≤ 4 %.
- Command switches and braking add no special spikes.
- **The sprint is "bang-bang".** At 7 m/s the front calf target jumps 0.81–0.82 rad (about 46°) in a single
  20 ms step (p99); the rear calves jump 0.70.
  - The calf target swings over a 2.2 rad range while the joint itself only moves 0.84 rad. The policy throws the
    target from end to end and the motor never catches up.
  - Over the last 4 s of the dash, the gap between "where we tell the calf to be" and "where it is" is 0.82–1.03 rad
    typically, and 1.4 rad at p99.
  - The thigh torque p99 is 97 % of its 40 Nm limit.

**Why it matters:** on a real motor this means full-torque slamming every stride: gearbox shock, heat, current
spikes. The organiser's 0.237 "action std" number turned out to be policy noise, not motion, so it was not the problem.

---

## Phase 0b. A hand probe: does smoothing cost speed?

**Why:** before building a whole search, check that a fix is possible at all, and how expensive it is.

**What we did** (`calfrate.py`, `dash_probe.py`): a bolt-on rule. Each calf target may move at most r per 20 ms step
from the previous one. We ran the 100 m dash at 0 and 20 ms delay, seeds 0–2.

| calf limit per step | peak speed change | note |
|---|---|---|
| 0.5 rad | −0.10 m/s, 100 m 16.74 s | no loss at 20 ms |
| 0.25 rad | −0.89 m/s | self-contacts at 20 ms |
| 0.125 rad | −2.3 m/s | |

**What it told us:** mild smoothing is nearly free; strong smoothing kills the sprint. So there is a sweet spot
somewhere, and **0.5 rad was a guess**. You stopped the first training run (m19, trained with that guess) and asked
the right question: "how did you choose 0.5 rad?" That's where SSD came in: find the setting by measurement, step by
step.

---

## Phase 1. Define the problem: score, knobs, limits, test panel

**Why:** a search can only be as good as what it measures. This phase fixes what "better" means (the score), what we
are allowed to change (the knobs), what must not get worse (the limits), and where we look (the test panel).

### 1a. The score: what "smoother" means
**Score S:** the p99 of the target change per 20 ms step over **all 12 leg joints** (hips, thighs, calves), measured
over the last 4 s of the 7 m/s dash. Parent: 0.84 rad (m17a), 0.81 (m18v).
- **Why the sprint:** Phase 0 showed the problem lives there.
- **Why p99, not the mean:** the harm comes from the big slams, not the average motion.
- **Why all 12 joints:** fixing the calves while the thighs slam instead would not be a fix.
- Also reported: calves alone, thighs alone, braking (the same measure during the 7 → 0 stop), the target-to-joint
  gap, and torque rate.

### 1b. The knobs: what the rule may change
The rule is a small wrapper around the parent's output (`smooth.py`). With every knob "off" it returns **exactly**
the parent's action; we checked this bit for bit.

| knob | what it does, in plain words | range in the first screen | where the range came from |
|---|---|---|---|
| r_fc | front calves: max target change per step | 0.25–1.0 rad | 1.0 is above the parent's 0.84 jump, so nearly "off"; 0.25 is where Phase 0b already showed a big speed loss |
| r_rc | rear calves: same | 0.25–1.0 rad | same reasoning; the rear calves jump less (0.70), so they get their own knob |
| r_th | thighs: same | 0.25–1.0 rad | the thighs jump 0.51–0.76 rad in the sprint |
| e_ca | calves: target may be at most this far from where the joint is now | 0.4–1.6 rad | around the measured calf gap (1.4 rad at p99) |
| e_th | thighs: same gap limit | 0.4–1.4 rad | around the measured thigh gap (up to 1.19 rad) |
| α | blend: new action × α + previous action × (1 − α) | 0.4–1.0 | 1.0 = off; 0.4 = heavy averaging (a classic low-pass filter) |
| g | gate: smoothing always on, or only at commands above ~5 m/s | 2 levels | "only where the problem is" was a natural idea to test |

Why these three types (rate limit, gap limit, blend): they are the three standard ways to tame a jumpy controller.
Limit how fast the target moves, limit how far it runs ahead of the joint, or average it over time. We didn't know
which would work, so all of them went in and the search decided.

### 1c. The limits: what must not get worse
- **Speed:** peak ≥ 6.80 m/s and 100 m ≤ 16.75 s at 0 ms delay (parent minus ~0.1 m/s); at 20 ms, no worse than the
  parent. (Later you made this stricter: no speed loss at all.)
- **Safety:** 0 falls and 0 self-contacts at 0 / 10 / 20 ms.
- **Wheel clearance:** at first "≥ 38 mm". Changed to "**no worse than the parent in the same test**" when we found the
  parent itself has only 33.6 mm during the push.
- **Launch dip:** at first "≤ 3.5°". Changed to "**no more than 0.3° worse than the parent**", because the parent itself
  dips 3.9° by this measure.
- Wheel gap never below the parent's (your standing rule).

### 1d. The test panel: where we look
| test | why it is in the panel |
|---|---|
| 100 m dash at 0 ms | where the bang-bang is; gives the score and the speed |
| 100 m dash at 20 ms | smoothing adds lag on top of delay; the riskiest combination |
| 250 N side push at 9 s (top speed) | recovery needs fast leg moves, which a rate limit could block |
| braking 7 → 0 | the second place with big target jumps |
| 6 cm uneven ground at 5 m/s | ground hits need quick leg reactions |
| turn (3 m/s, 0.5 rad/s) | to check the rule stays silent where it is not needed |
| slope 15° at command 7, 25° at command 5 | added when m18v (a slope climber) became the parent: smoothing must not stop the climbing stride |

Each test runs on several seeds (a seed = a different draw of sensor noise and terrain).

---

## Phase 2. Measure the noise

**Why:** the same model gives slightly different numbers on different seeds. Before comparing settings we have to
know how big that wobble is, so we can tell a real difference from luck.

**What we did** (`spanel.py`, `spreport.py`, `step2_noise.md`): the parent and the hand point (calves 0.5 rad) on
3 seeds × 6 tests = 36 runs, in 37 seconds on Mars.

**What we found:**
1. **The dash is very repeatable.** Peak wobbles ±0.015 m/s, so a 0.1 m/s loss is about 7 sd: 3 seeds per setting
   are plenty.
2. **Push and uneven ground are chaotic.** Clearance wobbles 4–8 mm between seeds. They can only be pass / fail
   guards, not a ranking.
3. **Limiting only the calves makes the thighs take over.** Calf jump 0.84 → 0.50, but the thighs stay at 0.78 and
   their gap even grows. So the thigh knobs are needed.
4. **The "only when fast" gate has a flaw.** It looks at the command, and during braking the command is 0, so it
   would switch off exactly where smoothing helps braking most.
5. **The hand point sits right on the speed limit** (−0.104 m/s against a 0.1 limit).

Also caught here: a bug in my panel (the evaluator's "progress" is metres, not percent), fixed before the screen.

---

## Phase 3. Screen: which knobs matter? (Morris method)

**Why:** 7 knobs × 4 levels each = 16,384 combinations; we cannot test them all. A screen tells us cheaply which
knobs actually change the result, so the careful search later only needs those.

**How the Morris method works:**
- Start at a random setting.
- Move **one knob** by two levels and measure how much the score, the speed and every limit changed. That change is
  the knob's "effect" at that spot.
- From there, move the next knob, until all 7 have moved once: one "path" of 8 settings.
- Do 8 paths from starting points spread far apart: **64 settings**.

Per knob you get two numbers:
- its average effect (does it matter?);
- how much its effect varies from spot to spot (does it interact with other knobs?).

Cost: 64 settings × 8 tests × 3 seeds = 1,536 runs, about 30 minutes on Mars.

**What we found (first screen, wide ranges)** (`morris_s_report.txt`):
- **0 of 64 settings stayed inside the speed limits.** Median peak 5.28 m/s against the parent's 6.91.
- The **calf gap limit** was the speed killer: from strict to loose it changed peak by 1.68 m/s and the 100 m time by
  7.4 s. Its strict levels (0.4 / 0.8 / 1.2) were all below the parent's normal sprint gap (1.45), so they starved
  the gait.
- The **blend** smoothed a lot but acted like extra delay. It caused falls at 20 ms, a worse launch dip and slower
  climbing; even α = 0.8 alone cost about 0.7 m/s.
- The **front-calf rate limit** gave real smoothing for little speed.
- The gate did nothing.

**The lesson (now in the method write-up):** before a screen, test each knob **alone at its strictest setting**, and
shrink any range where one knob by itself already breaks a hard limit. Otherwise most of the screen lands on a
collapsed robot and measures the wrong thing.

### Phase 3b. Screen again, in sensible ranges, with single-knob edge tests
New ranges:
- rates 0.4–1.0 rad;
- calf gap 1.3–1.7 rad (around the parent's own 1.45), thigh gap 1.0–1.4 (around its 1.19);
- blend 0.9–1.0;
- gate dropped, so smoothing is always on and braking gets smoothed too.

Plus **6 edge tests**: each knob alone at its strict end.

**What we found** (`morris_s_3b_report.txt`):
| knob | smoothing gained | speed cost (peak / 20 ms peak) | smoothing per m/s lost |
|---|---|---|---|
| front-calf rate | 0.163 | 0.14 / 0.04 m/s | **1.16, best value** |
| blend | 0.053 | 0.06 / 0.06 | 0.84, but slows 15° climbing |
| thigh rate | 0.082 | 0.25 / 0.31 | 0.33, expensive |
| rear-calf rate | 0.043 | 0.12 / 0.02 | 0.35, poor value |
| gap limits | ~0.01 | small | do nothing in this range, so dropped |

5 of 56 settings were inside every limit; the best was 8 % smoother overall (calves 29 %).

---

## Phase 4. Fine search on the knobs that matter

**Why:** now that we know only two knobs are worth it (front calves and thighs), we search them finely and fit a
smooth surface, to find the best point and to see how sharp the trade-off is.

**What we did** (`grid_s.py`, `grid_s_report.txt`): a grid of front-calf limit {0.45, 0.5, 0.55, 0.6, 0.7, 0.8} ×
thigh limit {0.6, 0.7, 0.8, 1.0} = 24 settings, all other knobs off, 8 tests × 3 seeds. Then a quadratic surface fitted to
each result.

**What we found:**
- **The overall score is simply the worse of the two groups.** Below about 0.7 rad, each group's smoothness equals its
  own limit. So the best point sets both limits close together rather than squeezing one hard.
- **The binding limit is the 20 ms delay.** Thighs at 0.6 fail it every time, and 0.7 sits right at the edge.
- Calves below 0.55 cost the dash peak.
- **Best point: front calves 0.6, thighs 0.7.** Score 0.700 (−13 %), peak −0.025. The fitted surface agreed:
  0.58 / 0.70.

---

## Phase 5. Confirm on fresh seeds

**Why:** a "best" point picked on the same seeds it was searched on is usually a bit lucky. Fresh seeds show whether
it holds.

**What we did** (`confirm_s.py`, `confirm_s_report.txt`): four candidates and the parent on **6 new seeds (3–8)**,
all tests, compared **paired** (each candidate against the parent on the same seed, which cancels most noise).

| | calves 0.6 + thighs 0.7 | calves 0.6 only |
|---|---|---|
| overall smoothness (parent 0.821) | −0.121 (−15 %) | −0.061 (−7 %) |
| calves / thighs | −24 % / −13 % | −24 % / unchanged |
| braking | −0.10 | −0.11 |
| peak at 0 ms | −0.026 m/s | −0.023 m/s |
| 100 m at 20 ms | **+0.087 s slower** | **no loss** |
| falls / self-contacts | 0 | 0 |

Both held up on fresh seeds.

---

## Phase 6. Qualification: the full battery

**Why:** the panel only looks at 8 situations. Qualification checks the winner everywhere else (the team's full
battery of 114 cases on 3 noise seeds, plus extra obstacle runs on 6 more seeds) to catch anything the panel
couldn't see.

**What happened:**
- The battery came out **even** with the parent: 278 vs 277 of 342.
- At first I reported an obstacle "failure". It came from **10 cm bars and the mixed course**, which you had told me
  many times do not count. I even ran a fix round with a "jolt release" gate for it.
- **Recounted correctly** (uneven 4 / 8 cm and 10 cm blocks only): parent 74/81, rule 73/81. That's even.
- In the fix round, both rules passed blocks 6/6, so **the release gate is not needed**.

**Lesson:** the panel needs a test for every kind of fast correction the parent makes, and the counting rules (what
is in scope) must be fixed before qualification, not argued after.

---

## Phase 7. The decision

Two rules qualified. Your rule from objective 3 planning, "**speed must not drop at all**", decided it:
- calves + thighs costs 0.09 s on the 20 ms dash;
- calves-only costs nothing there, and gives the calves (the worst slammers) the same −24 %.

**Chosen: front calves limited to 0.6 rad per 20 ms step, nothing else.**

---

## Phase 8. Distil (running now)

**Why:** a bolt-on rule only clips what the policy wants. A trained student can learn a gait that doesn't *need* the
big calf swings, so it may keep the smoothing with even less speed cost, and it is one network to deploy.

**What we did:** training run **m20** on Mars:
- a copy stage from m18v @4724, the same recipe that made m18v (310 updates);
- the teacher is m18v with the 0.6 rad front-calf limit;
- copy weight 1000, with PPO still active.

Before launch we checked the teacher: identical to m18v on every joint except the front calves, which are always
within the limit.

**What comes next** (autopilot): the same fresh-seed panel, the battery without bars / steps / mixed, the slopes, and
the paired speed check against m18v. If it is smoother with no speed loss and no new failures, m20 becomes the parent
for objective 3.

---

## The lessons, in one list
1. **Measure before fixing** (Phase 0): the problem was only in the sprint, not everywhere.
2. **A quick hand probe** (Phase 0b) shows whether a fix is possible and roughly what it costs.
3. **Write the score, knobs, limits and panel down first** (Phase 1); every later number depends on them.
4. **Measure the noise** (Phase 2) before ranking anything.
5. **Test each knob alone at its strict end before screening** (Phase 3); otherwise the screen measures a broken
   robot.
6. **Let the screen drop knobs** (Phase 3b): 7 knobs became 2.
7. **Confirm on fresh seeds, paired** (Phase 5).
8. **Qualify on everything, with the scope rules fixed in advance** (Phase 6).
9. **Let the team lead's rule decide between finalists** (Phase 7): here, "no speed loss".

Files: `collab/obj2/` (erratic.py, calfrate.py, smooth.py, spanel.py, morris_s.py, grid_s.py, confirm_s.py,
fix_s.py and their reports); the general method is in `plans/steer_search_distil_paper.md`.
