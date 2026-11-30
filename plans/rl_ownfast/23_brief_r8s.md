# Brief 23: r8s, speed on slopes up to 25 deg (1 Dec 2026, 02:30)

Owner (1 Dec): main slope target = maximise speed up to 25 deg. Slope commands start at 3 m/s and rise to 6 m/s in a
curriculum, no low speeds. Build on r7t2 @70 (hip-hold teacher off).

## Measured on r7t2 @70 (2 m high ramps, flipped law, measured leg curve; climb mean / descent mean / descent peak, m/s)

| ramp | cmd 2 | cmd 3 | cmd 4 |
|---|---|---|---|
| 20 deg | 1.23 / 2.44 / 2.82 | 2.01 / 3.12 / 3.56 | 2.66 / 3.38 / 4.04 |
| 25 deg | 1.00 / 2.59 / 3.14 | 1.72 / 3.16 / 3.74 | 2.13 / 3.37 / 4.07 |

No falls at 1 - 5 m/s commands on 20 - 30 deg. On the climb the wheel torque is at its available maximum (3.1 of 3.2
N m at 30 deg, 2.6 of 2.7 at 20 deg) and the rims slip (rim 1.15 vs body 0.69 m/s at 30 deg, cmd 2): more climb speed
has to come from the legs. Downhill at low commands the wheels can brake with about 1 N m each (flipped law).

r6b2 (the 30 Nov slope stage redone from r7t2 @70 with the hold off; commands 1 - 2 m/s, 20 - 30 deg, BC x 0.25 on
moving slope rows, overspeed penalty): every margin intact, but slope speeds unchanged within 0.07 m/s at @70.
In its training the slope tiles had about 15 - 20 % failed episodes at 1 - 2 m/s (many with payload).

## r8s (built: config phase4_r8_env_cfg.py on r6b, launcher scripts/rl_ownfast/r8s_train.sh, tests pass)

- Slope tiles 15 % of envs (pyramid down / inverted up, 24 m tiles = 10.5 m of slope per side), grade 20 -> 25 deg.
- Moving slope rows: vx U(3, cap_env), straight. cap_env starts at 3.0; at the env's reset +0.25 (max 6) if the
  episode did not fail and mean forward speed >= 0.85 x mean command, -0.25 if it failed or ratio < 0.6.
- Reward on moving slope rows: min(v_forward, cmd) / cmd, weight 1; r6b's overspeed penalty (weight 2) kept.
- BC to the anchor x 0.25 on moving slope rows (as r6b), full elsewhere. Lateral teacher as r6a2; no mid-speed teacher
  (anchor r7t2 holds flat tracking); hip hold off; delay shares as r7t2. Start and anchor: r7t2 @70. 90 updates.
- Gate: ramps at 1 - 6 m/s commands on 20 / 25 / 30 deg (climb / descent speeds reported), everything else as before.

## Questions (<= 200 words, read only this file)

a. The base climbs 25 deg at 1.7 m/s for a 3 m/s command, so the 0.85 promotion ratio will rarely be met at the start
   and caps would stay at 3. Should promotion use progress relative to the current cap differently (e.g. ratio 0.6, or
   "no fall" only), or is staying at 3 until the climb improves the right behaviour?
b. Is BC x 0.25 loose enough for a leg-driven climb to appear in 90 updates, or lower it (0.1 / 0) on slope rows?
c. Is the progress reward weight 1 sensible next to the existing tracking terms, or is there a better-proven term?
d. Main risk to the flat behaviour and what to check at update 20.

## Codex review (1 Dec, 02:45) and what changed

a. Start at 3 and let the cap rise, but not with 0.85 and not on "no fall" alone: the 25 deg baseline is 0.57. Judge the
   CLIMB only (downhill speed masks a weak climb), promote near 0.6. -> ratio over climbing steps (body rising > 0.3
   m/s), up at 0.6, down at 0.4 or on a failed episode, at least 50 climbing steps.
b. 0.25 may not be loose enough; keep it first, and if update 20 shows no change in climb speed or leg motion, try
   0.10 on slope rows before removing BC.
c. Weight 1 is a reasonable start; log the weighted terms (Episode_Reward/r8_progress, r6b_over) before tuning.
d. Shared updates can still move flat behaviour: at update 20 compare flat speed error, falls and the dash against
   r7t2 @70 (the early screen runs dash, gain, launch, mid and slope).
