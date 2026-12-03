# 211 — Keep m17a @4415

## 1. What the wrappers changed

I would stop the wrapper search here. I rescored the saved noise-seed-1 trajectories using m17a’s tolerance for the same case, case seed and push index. Each pass requires planar velocity error to stay inside tolerance for a continuous 0.5 s. The last column averages the six isolated side pushes and measures peak lateral displacement from the position at push onset.

| Policy | Passes, own tolerance /18 | Passes, m17a tolerance /18 | Isolated side passes, m17a tolerance /6 | Mean peak lateral displacement |
|---|---:|---:|---:|---:|
| m17a | 9 | 9 | 0 | 0.62 m |
| A1 | 12 | 9 | 0 | 0.61 m |
| A2 | 14 | 10 | 1 | 0.62 m |
| B1 | 9 | 10 | 0 | 0.66 m |
| AB | 9 | 10 | 0 | 0.64 m |
| yc02 | 12 | 13 | 2 | 1.21 m |

**A2’s apparent five-pass gain shrinks to one at fixed tolerance.** Its two isolated-side passes under its own tolerance both occur on case seed 2. The qualifying intervals start just 0.06 and 0.08 s after the force ends, and both runs are well outside tolerance near +4 s. The evaluator credits those early intervals even if the robot subsequently loses speed. The gain helps small-command yaw tracking, but these passes give little evidence that it shortens the weave.

**B1 has a steady effect at a yaw command of 0.3** (+0.22 m/s with achieved yaw changing from 0.16 to 0.15 rad/s). It recovers zero isolated sides on this screen. Its gate closes at a yaw command of 0.6 and fades with *estimated* speed between 5.0 and 5.6 m/s. The commands and measured body speeds alone cannot establish how long that gate was closed. B2’s self-contact at 0.2 already violates the acceptance gate.

**The speed/yaw trade is measurable.** The sweep from standing shows a steep change between commands of 0.3 and 0.5 rad/s. It cannot distinguish a discrete learned gait switch from a continuous trade, or identify which training objective caused it. Heading hold and yc02 both show how much speed m17a can retain when asked to do less recentering. With yc02 the mean peak side excursion nearly doubles. I would read yc01 and yc015 as measurements of that trade under the current rule. The only different wrapper I see a rationale for would accelerate *after* steering demand subsides. It would need evidence of repeatable residual speed loss after commanded and achieved yaw settle, with enough time left for the dwell. These screens do not establish that opportunity.

## 2. Step 3

**Skip the 310-update run on present evidence.** A useful student could honor the initial turn, arrest lateral motion with less overshoot, and regain forward speed as the yaw command unwinds. That is a narrower learning target than sustaining 6.6 m/s through a commanded 0.5 rad/s turn. On the saved single-side runs, the worst planar error in m17a’s best half-second averages about 0.66–0.67 m/s, against a mean single-push tolerance of 0.49 m/s. The relevant improvement is in that whole interval.

Stage 57 already applies copy supervision on recovery rows. Reducing its weight gives PPO more freedom there. The four-second recovery reward favors lower instantaneous planar velocity error, so earlier reacceleration can earn reward, but cutting the turn can earn it too. That term gives no specific credit for the uninterrupted dwell or for recentering with yaw priority. There is no evidence that 310 updates will select the desired behavior. I would reopen Step 3 only if paired traces show a repeatable opportunity at matched yaw tracking and lateral excursion, and training has enough fast, line-held recovery rows where the copy gradient opposes that improvement.

## 3. Recommendation to the team lead

Keep m17a @4415 under the yaw-first rule and report its official 31/54 push recoveries alongside the finding that m17a recovers 27/27 isolated pushes at m14’s tolerances, while m14 recovers 0/27 at m17a’s. Accept the remaining line-recovery misses for this submission and reopen yaw clipping only if the team explicitly accepts greater lateral excursion during transient top-speed corrections.
