# xTerra's evaluation of our submission of 29 Nov (s3d @2270), re-evaluated 30 Nov

Pasted by the team lead on 30 Nov ~18:00 ("this is what xTerra said about my submission yesterday (s3d)"). Verbatim:

> **4389: 0 falls · 0 self-contact**
>
> 4389. Fell in 0 scenarios, with no self-contact in any. Fastest clean run: 6.03 m/s. New policy (re-evaluated 30 Nov),
> with a new declared range (vx −1 to 7, vy ±0.5, yaw ±1); still a clean sweep of flat, the 15° slope and the 25° slope.
>
> Where it fell: nowhere, and both pushes held.
>
> Self-collision: none, with wide margins: the tightest rows are the 15° vx +7 at 0.044 m and the 25° vx +7 at 0.051 m,
> and flat at 0.063 m (vx +7).
>
> What it does well: safety. Flat tracking up to 6 m/s is faithful (peaks 0.9, 1.9, 2.8, 3.5, 4.8 and 5.85 for commands
> 1 to 6), and the whole run stays clear of contact.
>
> Where it loses points
> * Speed at the top: a 7 m/s command peaks at 6.03 m/s, and the 4 m/s step is low (3.5).
> * Reverse: −1 delivers only −0.36 m/s on flat, −0.20 on 15° and −0.03 on 25° (it barely backs up).
> * Lateral: vy ±0.5 on flat delivers ±0.06 m/s, and on the slopes it delivers 0 (a dead band).
> * Slopes: vx +7 delivers 3.53 m/s on 15° but only 0.80 m/s on 25°.
>
> 10 kg payload (COM +5, +5, +10 cm, flat tests): 0 falls, tightest clearance 0.056 m (vx +7) against 0.063 unloaded.
> Speeds drop at the top (6 and 7 m/s peak at 5.19 and 5.54 against 5.85 and 6.03).
>
> What to improve
> 1. Add lateral commands (0.2 to 0.5 m/s) and reverse starts to training; both are close to zero output.
> 2. Slope climbing: the 25° ramp is held but not climbed; a gentle slope curriculum with climbing commands would turn
>    safety into progress.
> 3. Because the margins are large, the speed command can be raised past 7 m/s.

## What this tells us about their test (my reading, 30 Nov)

- Terrains: flat, a 15° slope, a 25° slope. No obstacle course is mentioned.
- Commands: the DECLARED range is swept (vx −1 to 7 in steps of 1, vy ±0.5, yaw ±1). They report the PEAK speed per
  command step.
- Also: two pushes, and a 10 kg payload with the centre of mass moved (+5, +5, +10 cm) on flat.
- Safety is scored by falls, self-contact and the smallest clearance between bodies (ours 0.044 to 0.063 m).
- Points lost by s3d: top speed (6.03) and the 4 m/s step (3.5), reverse (−0.36), lateral (0.06), slope climbing
  (3.53 on 15°, 0.80 on 25°).
