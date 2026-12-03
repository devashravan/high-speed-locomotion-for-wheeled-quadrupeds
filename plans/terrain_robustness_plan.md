# Terrain robustness plan (3 Dec 2026, revision 2)

**Objective (team lead, 3 Dec):** speed AND robustness. Keep m16f's 6.9 m/s and remove every fall, self-contact and
early end on field grounds. Generalise from features; do not train on the 25 named grounds. Awaiting the team lead's
go; only measurements have been run.

Sources: GPT round 208 (`D:\inter iit\collab\208_codex_reply.md`), the pack audit and tools
(`D:\inter iit\collab\sprint_chk`). Revision 1 started from m15; the team lead rejected that (speed must not drop).

## 1. Where we stand (measured)

25 field grounds, corrected (judge's motor law, rolling drag x1, scattered cobblestones), 100 m at command 7,
3 seeds = 75 dashes per model. No fall and no unfinished dash anywhere.

| Model | Peak on flat | Dashes with a self-contact | Where |
|---|---|---|---|
| m15 @3598 | 6.61 m/s | 2 of 75 | packed snow 1, football pitch 1 |
| sd50 | 6.79 m/s | 3 of 75 | packed snow 2, sports hall 1 |
| m16f @3907 | 6.90 m/s | 6 of 75 | packed snow 3, football pitch 2, sports hall 1 |

- The contact is always a REAR calf folding into its own hip at top speed.
- Only three grounds: packed snow (friction 0.20-0.30), sports hall (0.55-0.65, no bumps), football pitch.
  The other 22 grounds are clean for all three models on all seeds.
- m15 is not cleaner in kind, only in count: starting from it would give up speed for nothing.

**Rule test on m16f** (no training; rule = small calf offsets active only at sprint speed; 8 grounds x 3 seeds):

| Version | Flat peak | Football | Sports hall | Packed snow | Other grounds |
|---|---|---|---|---|---|
| m16f as is | 6.89-6.90 | 2 of 3 touch | 1 of 3 | 3 of 3 | clean |
| rear calf +0.02, front calf -0.02 | 6.90 | 0 of 3 | 0 of 3 | 3 of 3 | clean |
| rear calf +0.02 | 6.83-6.87 | 0 of 3 | 0 of 3 | 2 of 3 | clean |
| rear calf +0.03, front calf -0.02 | 6.88-6.90 | 0 of 3 | 0 of 3 | 1 of 3 | clean |

The rule removes the contact on the football pitch and the sports hall with no speed loss. Packed snow improves but
is not solved by a fixed offset: that one needs training on low grip.

## 2. What training lacks (from the resolved config of stage 53_m14)

1. **The failing contact does not end an episode.** Only leg-to-leg contacts terminate.
2. **Grip never varies in a run.** One friction value per environment, shared by the four wheels, never below 0.25.
3. **No sprinting on small relief.** Non-flat ground is heightfield obstacles (2-10 cm); top-speed commands are drawn
   on flat tiles only.

## 3. Steps, in order

**Step 0 - Preflight, no training.** Must pass before any optimizer update:
- the rear calf on the hip is flagged by the training env and by the evaluator alike;
- nothing ends a 100 m dash wrongly: the uneven-lane "drive-off" term, tile edges (a 24 m tile lasts 1.7 s at 7 m/s),
  the 20 s time-out;
- the new friction map re-draws at every reset and each wheel reads its own patch;
- every reward term whose weight or multiplier is silently zero is listed;
- a zero-height shape ground coasts down like the plane (no heightfield-style drag) and the simulator holds the
  shapes at 4096 environments.

**Step 1 - Fast fix: m16f + rule, short fine-tune.** Parent m16f @3907. Teacher = m16f with the best rear-calf rule
(the +0.03 / -0.02 version or stronger, test running), labels on flat straight unloaded rows, m16f itself held
everywhere else, about 200 updates. Expected: football pitch and sports hall clean at 6.9 m/s. Checked for wheel gap
and launch before it is used as a teacher.

**Step 2 - Own-leg safety in training.** The calf-hip contact becomes a real termination, with a warning cost that
starts before the knee reaches the fold (rear knee angle with a 20 ms look-ahead). Sprint held by the copy term.

**Step 3 - Features, not grounds.** Re-drawn every episode, never the pack's layouts:

| Feature | Randomised | Purpose |
|---|---|---|
| Grip | friction 0.15-1.2, patches 0.5-5 m, per wheel, left / right splits | snow, hall, painted lines, real ground |
| Small relief | caps 0-3 cm high, 5-80 cm wide, random density; cross ribs 0-2.5 cm, random spacing and angle; slow undulation | tufts, stones, joints, furrows, pitch |
| Rolling drag | x0.7-1.5 | unknown real drag |
| Contact stiffness | hard to slightly soft | hard floor vs turf |
| Motor margin | torque and no-load speed a few percent under the measured curve | unit-to-unit spread |
| Timing | delay that varies inside a run | control-loop jitter |

Sprint commands (5.6-7 m/s) on these rows too, as standing 100 m dashes. Curriculum: start at 4.5-5.6 m/s and half
relief, raise one of the two at a time. Old skills (standing, launch, payload, pushes, tracking, old obstacles) held
by the copy term at full weight; the feature rows get no copy term except the teacher's sprint labels.
Relief built from shapes on a plane, never a heightfield. Dense tuft fields only if the capacity test passes;
start with grip patches, pitch domes and ribs.

**Held-out test of generalisation.** The 25 named grounds are the exam, never training data. In addition two whole
feature types stay out of training (ribs as on the farm field; dense small caps as on wood chips) and are tested
unseen.

**Pilot for step 2-3.** 4096 environments, 80 updates, checkpoint every 20, grip rows first. Stop at once if the
training and evaluator contact flags disagree, if no row reaches high speed, or if wheel gap or launch is violated.
Stop at 80 if clean finishes do not improve at the same speed.

## 4. Gate

- **Speed:** peak on flat not below m16f (6.88 m/s, 36 seeds).
- **Field screen:** 25 grounds x 3 seeds x 4 delays (0 / 10 / 20 / 30 ms) = 300 dashes at command 7. A dash passes
  with a 100 m finish and no fall, self-contact, body contact or other early end. Promotion needs 300 / 300.
- **Kept:** wheel gap >= m15's at 0 / 10 / 20 ms, launch dip <= 4 deg, no nose-up, action std < 0.3, pushes, 10 kg
  payload and tracking not worse than m14, obstacles >= 94 / 108 with <= 3 falls.
- **Finalist:** 25 grounds x 10 fresh layouts x 4 delays = 1000 dashes, zero failures.
- **Evidence rule:** 1 of 6 against 2 of 6 decides nothing; zero failures in n runs only bounds the rate under ~3 / n.

## 5. Risks and open points

- **Packed snow at 6.2 m/s** is the hard case: every model touches there, and the rule alone does not fix it.
- **Simulator capacity** for shape grounds at 4096 environments is untested.
- **Run-to-run spread:** obstacle scores move about +-7 between training seeds; two seeds per recipe, select on the gate.
- **10 cm block falls** of the m16 students are not explained yet; they need impact traces before a training change
  is aimed at them.
- GPT would hold the stride copy back until safety is proven on m15. With m16f as parent the copy stays on from the
  start; if the pilot shows the sprint and the safety terms fighting, that is the first thing to revisit.
